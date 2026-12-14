"""
trend_score.py - Minervini Trend Template scoring (educational screening tool).

Computes moving averages and 52-week range with SQL window functions over
the local price_history cache, then scores the 8 Trend Template rules in
Python. This is a screening heuristic, not investment advice -- output
copy must stick to objective "N of 8 rules passed" language.
"""
import numpy as np

from app.services.price_history import DB_PATH, ensure_fresh, get_row_count
import sqlite3

MIN_ROWS_FOR_FULL_SCORE = 252

BENCHMARKS = {
    "US": "SPY",
    "CRYPTO": "SPY",
    "TW": "0050.TW",
    "HK": "2800.HK",
}

_TREND_SQL = """
WITH price_with_ma AS (
    SELECT
        symbol,
        date,
        close,
        AVG(close) OVER (
            PARTITION BY symbol ORDER BY date
            ROWS BETWEEN 49 PRECEDING AND CURRENT ROW
        ) AS ma_50,
        AVG(close) OVER (
            PARTITION BY symbol ORDER BY date
            ROWS BETWEEN 149 PRECEDING AND CURRENT ROW
        ) AS ma_150,
        AVG(close) OVER (
            PARTITION BY symbol ORDER BY date
            ROWS BETWEEN 199 PRECEDING AND CURRENT ROW
        ) AS ma_200,
        MAX(close) OVER (
            PARTITION BY symbol ORDER BY date
            ROWS BETWEEN 251 PRECEDING AND CURRENT ROW
        ) AS high_52w,
        MIN(close) OVER (
            PARTITION BY symbol ORDER BY date
            ROWS BETWEEN 251 PRECEDING AND CURRENT ROW
        ) AS low_52w,
        ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date) AS rn,
        FIRST_VALUE(close) OVER (
            PARTITION BY symbol ORDER BY date
            ROWS BETWEEN 251 PRECEDING AND CURRENT ROW
        ) AS close_252d_ago
    FROM price_history
    WHERE symbol = :symbol
),
ma_200_trend AS (
    SELECT
        symbol,
        date,
        ma_200,
        ma_200 - LAG(ma_200, 20) OVER (PARTITION BY symbol ORDER BY date) AS ma_200_change_20d
    FROM price_with_ma
)
SELECT
    p.symbol, p.date, p.close, p.ma_50, p.ma_150, p.ma_200,
    p.high_52w, p.low_52w, p.rn, p.close_252d_ago,
    t.ma_200_change_20d
FROM price_with_ma p
JOIN ma_200_trend t ON p.symbol = t.symbol AND p.date = t.date
ORDER BY p.date DESC
LIMIT 1;
"""


def _query_latest(symbol: str) -> dict | None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(_TREND_SQL, {"symbol": symbol}).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def _return_252d(data: dict) -> float | None:
    """Simple 252-trading-day return: (close_now / close_252d_ago) - 1."""
    if not data or data.get("close_252d_ago") in (None, 0):
        return None
    return data["close"] / data["close_252d_ago"] - 1


def calculate_relative_strength(symbol_return_252d: float | None, benchmark_return_252d: float | None) -> float | None:
    """
    Wealth relative: (1 + stock return) / (1 + benchmark return).

    Greater than 1 means the stock outperformed the benchmark over the
    trailing year. This is NOT the official IBD RS Rating (1-99 percentile
    vs the whole market).

    Dividing the raw returns is wrong when either return is negative.
    In a down market the stock that fell further produces a ratio above 1
    and was scored as outperforming. Comparing wealth relatives keeps
    "> 1 means outperformed" true for negative returns as well.
    """
    if symbol_return_252d is None or benchmark_return_252d is None:
        return None
    numerator = 1 + symbol_return_252d
    denominator = 1 + benchmark_return_252d
    if numerator <= 0 or denominator <= 0:
        return None
    return numerator / denominator


def score_trend_template(data: dict, rs_ratio: float | None, rows_available: int) -> dict:
    """
    data contains: close, ma_50, ma_150, ma_200, high_52w, low_52w, ma_200_change_20d
    Returns a 0-N score (N = number of rules that could be evaluated) plus
    per-rule pass/fail detail. Rules that need history we don't have yet
    are marked N/A instead of being silently scored as failing.
    """
    def enough(days_needed: int) -> bool:
        return rows_available >= days_needed

    checks = []

    if enough(150):
        checks.append(("Price > MA150 and MA200", data["close"] > data["ma_150"] and data["close"] > data["ma_200"]))
    else:
        checks.append(("Price > MA150 and MA200", None))

    if enough(150):
        checks.append(("MA150 > MA200", data["ma_150"] > data["ma_200"]))
    else:
        checks.append(("MA150 > MA200", None))

    if enough(220) and data.get("ma_200_change_20d") is not None:
        checks.append(("MA200 trending up (20d)", data["ma_200_change_20d"] > 0))
    else:
        checks.append(("MA200 trending up (20d)", None))

    if enough(150):
        checks.append(("MA50 > MA150 and MA200", data["ma_50"] > data["ma_150"] and data["ma_50"] > data["ma_200"]))
    else:
        checks.append(("MA50 > MA150 and MA200", None))

    if enough(50):
        checks.append(("Price > MA50", data["close"] > data["ma_50"]))
    else:
        checks.append(("Price > MA50", None))

    if enough(252):
        checks.append(("Price >= 30% above 52w low", data["close"] >= data["low_52w"] * 1.30))
    else:
        checks.append(("Price >= 30% above 52w low", None))

    if enough(252):
        checks.append(("Price within 25% of 52w high", data["close"] >= data["high_52w"] * 0.75))
    else:
        checks.append(("Price within 25% of 52w high", None))

    if enough(252):
        checks.append(("RS ratio > 1.0 (outperforming benchmark)", rs_ratio is not None and rs_ratio > 1.0))
    else:
        checks.append(("RS ratio > 1.0 (outperforming benchmark)", None))

    evaluated = [passed for _, passed in checks if passed is not None]
    score = sum(1 for passed in evaluated if passed)
    max_score = len(evaluated)

    return {
        "trend_score": score,
        "max_score": max_score,
        "checks": [
            {"rule": name, "passed": passed if passed is not None else "N/A"}
            for name, passed in checks
        ],
        "note": "Simplified educational screening tool, not investment advice.",
    }


def get_trend_score(symbol: str, market: str = "US") -> dict:
    """Full pipeline for one symbol: refresh cache, run SQL, score, return."""
    market = market.upper()

    refresh_result = ensure_fresh(symbol)
    if refresh_result.get("status") == "no_data":
        return {"symbol": symbol, "error": f"No price history available for {symbol}"}

    rows_available = get_row_count(symbol)
    if rows_available < 50:
        return {"symbol": symbol, "error": f"Insufficient history ({rows_available} trading days, need at least 50)"}

    data = _query_latest(symbol)
    if not data:
        return {"symbol": symbol, "error": f"No price data found for {symbol} after refresh"}

    # Benchmark for relative strength
    benchmark = BENCHMARKS.get(market, "SPY")
    rs_ratio = None
    if rows_available >= 252:
        ensure_fresh(benchmark)
        bench_data = _query_latest(benchmark)
        symbol_ret = _return_252d(data)
        bench_ret = _return_252d(bench_data) if bench_data else None
        rs_ratio = calculate_relative_strength(symbol_ret, bench_ret)

    scored = score_trend_template(data, rs_ratio, rows_available)

    return {
        "symbol": symbol,
        "as_of_date": data["date"],
        "trend_score": scored["trend_score"],
        "max_score": scored["max_score"],
        "checks": scored["checks"],
        "raw_data": {
            "close": round(data["close"], 2),
            "ma_50": round(data["ma_50"], 2) if data.get("ma_50") is not None else None,
            "ma_150": round(data["ma_150"], 2) if data.get("ma_150") is not None else None,
            "ma_200": round(data["ma_200"], 2) if data.get("ma_200") is not None else None,
            "high_52w": round(data["high_52w"], 2) if data.get("high_52w") is not None else None,
            "low_52w": round(data["low_52w"], 2) if data.get("low_52w") is not None else None,
            "rs_ratio": round(rs_ratio, 2) if rs_ratio is not None else None,
        },
        "benchmark": benchmark,
        "note": scored["note"],
    }
