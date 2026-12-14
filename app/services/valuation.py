"""Sector anchors, financials models, and the cross-check around a DCF.

The sector table is a reviewed set of unlevered betas, default growth rates,
and median multiples. It is not a live peer sample. Yahoo's raw beta is kept
for display and is not the discount-rate input.

Operating companies are valued as FCFF at WACC. Banks, insurers, and
exchanges are valued with a dividend discount model and a justified
price-to-book, P/B = (ROE − g) / (Ke − g), because free cash flow is not a
meaningful claim on an exchange or a bank.

When the model value is more than 50% away from the market price or from
the sector-multiple value, the page shows a warning and a blended range.
"""

BETA_FLOOR = 0.60
BETA_CAP = 1.60
STAGE1_MIN = 0.00
STAGE1_MAX = 0.12
DEVIATION_LIMIT = 0.50

# Illustrative sector anchors. Unlevered betas are bottom-up style figures.
# P/E and EV/EBITDA are trailing medians used only as a cross-check.
_DEFAULT_SECTOR = {
    "key": "general",
    "label": "General",
    "model": "fcff",
    "unlevered_beta": 1.00,
    "default_growth": 0.05,
    "pe": 18.0,
    "ev_ebitda": 12.0,
}

_SECTORS = [
    {
        "key": "exchange",
        "label": "Exchanges and financial data",
        "industry": ("stock exchange", "financial data"),
        "sector": (),
        "model": "financial",
        "unlevered_beta": 0.90,
        "default_growth": 0.04,
        "pe": 22.0,
        "ev_ebitda": None,
    },
    {
        "key": "bank",
        "label": "Banks",
        "industry": ("bank",),
        "sector": (),
        "model": "financial",
        "unlevered_beta": 0.80,
        "default_growth": 0.03,
        "pe": 10.0,
        "ev_ebitda": None,
    },
    {
        "key": "insurance",
        "label": "Insurance",
        "industry": ("insurance",),
        "sector": (),
        "model": "financial",
        "unlevered_beta": 0.85,
        "default_growth": 0.03,
        "pe": 12.0,
        "ev_ebitda": None,
    },
    {
        "key": "financial",
        "label": "Other financials",
        "industry": ("capital markets", "asset management", "credit service"),
        "sector": ("financial",),
        "model": "financial",
        "unlevered_beta": 0.95,
        "default_growth": 0.04,
        "pe": 12.0,
        "ev_ebitda": None,
    },
    {
        "key": "internet_retail",
        "label": "Internet retail",
        "industry": ("internet retail",),
        "sector": (),
        "model": "fcff",
        "unlevered_beta": 1.15,
        "default_growth": 0.08,
        "pe": 14.0,
        "ev_ebitda": 10.0,
    },
    {
        "key": "internet",
        "label": "Internet and interactive media",
        "industry": ("internet content", "interactive media", "entertainment"),
        "sector": ("communication",),
        "model": "fcff",
        "unlevered_beta": 1.05,
        "default_growth": 0.08,
        "pe": 18.0,
        "ev_ebitda": 12.0,
    },
    {
        "key": "semiconductor",
        "label": "Semiconductors",
        "industry": ("semiconductor",),
        "sector": (),
        "model": "fcff",
        "unlevered_beta": 1.25,
        "default_growth": 0.08,
        "pe": 22.0,
        "ev_ebitda": 14.0,
    },
    {
        "key": "hardware",
        "label": "Consumer electronics",
        "industry": ("consumer electronics", "technology hardware"),
        "sector": (),
        "model": "fcff",
        "unlevered_beta": 1.10,
        "default_growth": 0.06,
        "pe": 28.0,
        "ev_ebitda": 21.0,
    },
    {
        "key": "technology",
        "label": "Technology",
        "industry": (),
        "sector": ("technology",),
        "model": "fcff",
        "unlevered_beta": 1.15,
        "default_growth": 0.07,
        "pe": 25.0,
        "ev_ebitda": 16.0,
    },
]


def match_sector(sector, industry):
    """Industry match wins over a broad sector match."""
    industry_l = (industry or "").lower()
    sector_l = (sector or "").lower()
    for row in _SECTORS:
        if any(needle in industry_l for needle in row["industry"]):
            return row
    for row in _SECTORS:
        if any(needle in sector_l for needle in row["sector"]):
            return row
    return _DEFAULT_SECTOR


def sector_beta(unlevered, debt, market_cap, tax, financial, yahoo_beta=None):
    """Relever a sector beta and keep it inside 0.6–1.6.

    Financial companies are not relevered. Their reported debt is mostly
    deposits or client balances, not corporate gearing.
    """
    beta = float(unlevered)
    if not financial and market_cap and market_cap > 0 and debt and debt > 0:
        beta = beta * (1 + (1 - tax) * (debt / market_cap))
    bounded = min(max(beta, BETA_FLOOR), BETA_CAP)
    yahoo = ""
    if yahoo_beta is not None:
        yahoo = f" Yahoo's raw beta is {float(yahoo_beta):.2f} and is not used."
    if financial:
        how = "Sector equity beta, not relevered on customer liabilities."
    else:
        how = "Sector unlevered beta, relevered on corporate debt / market cap."
    note = f"{how} Bounded to {BETA_FLOOR:.1f}–{BETA_CAP:.1f}.{yahoo}"
    return bounded, note


def bound_discount_rate(rate, risk_free, name="WACC"):
    """Keep the discount rate in a sanity band around the risk-free rate.

    Floor is the higher of 6% and the risk-free rate plus 3 points.
    Cap is the lower of 12% and the risk-free rate plus 8 points.
    """
    floor = max(0.06, float(risk_free) + 0.03)
    cap = min(0.12, float(risk_free) + 0.08)
    if cap < floor:
        cap = floor
    bounded = min(max(float(rate), floor), cap)
    if abs(bounded - rate) < 1e-9:
        note = f"{name} of {rate * 100:.2f}% sits inside {floor * 100:.1f}%–{cap * 100:.1f}%."
    elif bounded > rate:
        note = (
            f"{name} was raised from {rate * 100:.2f}% to {bounded * 100:.2f}% "
            f"(floor {floor * 100:.1f}%)."
        )
    else:
        note = (
            f"{name} was lowered from {rate * 100:.2f}% to {bounded * 100:.2f}% "
            f"(cap {cap * 100:.1f}%)."
        )
    return bounded, note


def anchor_stage1_growth(historical_cagr, consensus, sector_default):
    """Equal-weight blend of history, consensus, and the sector default.

    Each input is clipped to −5%..20% before the average, and the average
    is clipped to 0%..12%. Terminal growth is applied separately and must
    not exceed the risk-free rate.
    """
    sources = []
    if historical_cagr is not None:
        sources.append(("Historical revenue CAGR", float(historical_cagr)))
    if consensus is not None:
        sources.append(("Analyst revenue consensus", float(consensus)))
    sources.append(("Sector default", float(sector_default)))
    clipped = [min(max(value, -0.05), 0.20) for _, value in sources]
    blended = sum(clipped) / len(clipped)
    final = min(max(blended, STAGE1_MIN), STAGE1_MAX)
    detail = ", ".join(f"{name} {value * 100:.1f}%" for name, value in sources)
    note = (
        f"Stage-1 growth is the average of {detail}, clipped to "
        f"{STAGE1_MIN * 100:.0f}%–{STAGE1_MAX * 100:.0f}%."
    )
    return final, note


def justified_price_to_book(book_per_share, roe, cost_of_equity, growth):
    """P/B = (ROE − g) / (Ke − g). Returns (price, multiple) or (None, None)."""
    if book_per_share is None or book_per_share <= 0 or roe is None:
        return None, None
    if cost_of_equity <= growth:
        return None, None
    roe_used = min(max(float(roe), -0.05), 0.45)
    multiple = (roe_used - growth) / (cost_of_equity - growth)
    if multiple <= 0:
        return None, None
    return float(book_per_share) * multiple, multiple


def two_stage_ddm(dividend, stage1_growth, terminal_growth, cost_of_equity, years=5):
    """Five years of dividend growth, then a Gordon terminal value.

    ``dividend`` is the current annual dividend (D0). Year 1 is D0 × (1 + g).
    """
    if dividend is None or dividend <= 0 or cost_of_equity <= terminal_growth:
        return None
    value = 0.0
    payout = float(dividend)
    for year in range(1, years + 1):
        growth = stage1_growth if year <= years else terminal_growth
        payout = payout * (1 + growth)
        value += payout / ((1 + cost_of_equity) ** year)
    terminal = payout * (1 + terminal_growth) / (cost_of_equity - terminal_growth)
    value += terminal / ((1 + cost_of_equity) ** years)
    return value


def financial_prices(book, roe, dividend, stage1_growth, terminal_growth, cost_of_equity):
    """Average of justified P/B and a two-stage DDM, skipping any piece that is undefined."""
    pb_price, multiple = justified_price_to_book(book, roe, cost_of_equity, terminal_growth)
    ddm_price = two_stage_ddm(dividend, stage1_growth, terminal_growth, cost_of_equity)
    parts = [price for price in (pb_price, ddm_price) if price is not None and price > 0]
    if not parts:
        return None, pb_price, ddm_price, multiple
    return sum(parts) / len(parts), pb_price, ddm_price, multiple


def multiples_price(trailing_eps, ebitda, cash, debt, shares, sector_pe, sector_ev_ebitda):
    """Per-share value from sector P/E and, when EBITDA is usable, EV/EBITDA."""
    prices = []
    pe_price = None
    ev_price = None
    if trailing_eps and trailing_eps > 0 and sector_pe:
        pe_price = float(trailing_eps) * float(sector_pe)
        prices.append(pe_price)
    if (
        ebitda
        and ebitda > 0
        and sector_ev_ebitda
        and shares
        and shares > 0
    ):
        equity = float(ebitda) * float(sector_ev_ebitda) + (cash or 0) - (debt or 0)
        if equity > 0:
            ev_price = equity / shares
            prices.append(ev_price)
    if not prices:
        return None, pe_price, ev_price
    return sum(prices) / len(prices), pe_price, ev_price


def cross_check(model_price, multiples_price, market_price, limit=DEVIATION_LIMIT):
    """Warn when the model is more than 50% from the market or from multiples.

    The blended value averages the model and the multiples value. It is the
    headline only when the warning is on. Otherwise the headline stays the
    model value.
    """
    flags = []
    if market_price and model_price and abs(model_price / market_price - 1) > limit:
        flags.append("market")
    if multiples_price and model_price and abs(model_price / multiples_price - 1) > limit:
        flags.append("multiples")
    warning = bool(flags)
    if warning and multiples_price and multiples_price > 0:
        low = min(model_price, multiples_price)
        high = max(model_price, multiples_price)
        blended = (model_price + multiples_price) / 2
    else:
        low = high = blended = model_price
    if warning and "market" in flags and "multiples" in flags:
        text = (
            "The model value is more than 50% away from both the market price and the "
            "sector-multiple value. The headline is the average of the model and the multiples, "
            "and the football field shows the range."
        )
    elif warning and "market" in flags:
        text = (
            "The model value is more than 50% away from the market price. "
            "The headline is the average of the model and the sector multiples."
        )
    elif warning and "multiples" in flags:
        text = (
            "The model value is more than 50% away from the sector-multiple value. "
            "The headline is the average of the two, shown as a range."
        )
    else:
        text = ""
    return {
        "warning": warning,
        "warning_text": text,
        "blended": blended,
        "low": low,
        "high": high,
        "flags": flags,
    }


def reverse_fcff_growth(market_price, fcf_base, terminal_growth, discount, cash, debt, shares, project):
    """Stage-1 growth that sets the FCFF value equal to the market price."""
    if not market_price or market_price <= 0:
        return None

    def at(growth):
        result = project(fcf_base, growth, terminal_growth, discount, cash, debt, shares)
        if result is None:
            return None
        return result["target_price"]

    return _bisect_growth(market_price, at)


def reverse_ddm_growth(market_price, dividend, terminal_growth, cost_of_equity):
    """Stage-1 dividend growth that sets the two-stage DDM equal to the price."""
    if not market_price or market_price <= 0 or not dividend or dividend <= 0:
        return None

    def at(growth):
        return two_stage_ddm(dividend, growth, terminal_growth, cost_of_equity)

    return _bisect_growth(market_price, at)


def implied_pb_growth(market_price, book_per_share, roe, cost_of_equity):
    """Growth that makes justified P/B equal the market price, when P/B ≠ 1."""
    if not market_price or not book_per_share or book_per_share <= 0 or roe is None:
        return None
    if cost_of_equity is None:
        return None
    ratio = market_price / book_per_share
    if abs(ratio - 1) < 1e-6:
        return None
    return (ratio * cost_of_equity - roe) / (ratio - 1)


def _bisect_growth(target, pricer):
    low, high = -0.05, 0.25
    low_price = pricer(low)
    high_price = pricer(high)
    if low_price is None or high_price is None:
        return None
    if target < low_price or target > high_price:
        return None
    for _ in range(40):
        mid = (low + high) / 2
        price = pricer(mid)
        if price is None:
            return None
        if price < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2
