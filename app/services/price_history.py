"""
price_history.py - Local price cache backing the technical trend screener.

Stores daily OHLCV bars in a SQLite file so trend_score.py can run window
functions (moving averages, 52-week high/low) in SQL instead of pandas.

The DB file lives in the project root and is treated as a short-lived cache
for the current process/deploy, not durable storage -- Render's free-tier
filesystem is wiped on restart/redeploy, so every call checks freshness and
re-fetches from yfinance when data is missing or stale (>1 day old).
"""
import sqlite3
import os
from datetime import datetime, timedelta

import yfinance as yf

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "price_history.db")


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS price_history (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (symbol, date)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_price_symbol_date
        ON price_history (symbol, date)
    """)
    return conn


def _latest_date(conn, symbol: str):
    row = conn.execute(
        "SELECT MAX(date) FROM price_history WHERE symbol = ?", (symbol,)
    ).fetchone()
    return row[0] if row else None


def fetch_and_store(symbol: str) -> dict:
    """Pull ~18mo of daily bars from yfinance and upsert into SQLite.

    18 months covers the 200-day MA and 252-day (52-week) high/low with
    enough buffer for weekends/holidays.
    """
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="18mo")

    if hist.empty:
        return {"symbol": symbol, "status": "no_data"}

    conn = _get_conn()
    try:
        rows = [
            (
                symbol,
                idx.strftime("%Y-%m-%d"),
                float(row["Open"]) if row["Open"] == row["Open"] else None,
                float(row["High"]) if row["High"] == row["High"] else None,
                float(row["Low"]) if row["Low"] == row["Low"] else None,
                float(row["Close"]) if row["Close"] == row["Close"] else None,
                int(row["Volume"]) if row["Volume"] == row["Volume"] else 0,
            )
            for idx, row in hist.iterrows()
            if row["Close"] == row["Close"]  # skip NaN close rows
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO price_history
            (symbol, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return {"symbol": symbol, "status": "ok", "rows": len(rows)}
    finally:
        conn.close()


def ensure_fresh(symbol: str) -> dict:
    """Refresh a symbol's history only if it's missing or >1 day stale."""
    conn = _get_conn()
    try:
        latest = _latest_date(conn, symbol)
    finally:
        conn.close()

    if latest is None:
        return fetch_and_store(symbol)

    latest_dt = datetime.strptime(latest, "%Y-%m-%d")
    if datetime.now() - latest_dt > timedelta(days=1):
        return fetch_and_store(symbol)

    return {"symbol": symbol, "status": "fresh", "latest_date": latest}


def get_row_count(symbol: str) -> int:
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM price_history WHERE symbol = ?", (symbol,)
        ).fetchone()
        return row[0] if row else 0
    finally:
        conn.close()
