"""Discounted cash flow valuation.

Method
------
Yahoo's free cash flow is operating cash flow minus capital expenditure.
That figure is after interest, so it is not free cash flow to the firm.

* Operating companies: add back after-tax interest to reach FCFF, discount
  at WACC, then equity value = enterprise value + surplus cash − debt.
* Financial companies (banks, insurers, exchanges): interest is an operating
  cost, so it is not added back. The same cash flow is discounted at the
  cost of equity. WACC is not used.

Cash
----
Surplus cash for operating companies is cash and cash equivalents plus
short-term investments. Restricted cash is left out.

Exchanges and clearing houses report client margin and clearing funds inside
balance-sheet cash. HKEX's own cash flow statement excludes those balances.
When cash-flow cash is less than half of balance-sheet cash, the model uses
the cash-flow figure (for HKEX at 31 Dec 2025 that is HK$19.353bn, equal to
corporate-fund cash minus the skin-in-the-game reserve) and does not add
short-term investments, because Yahoo does not split corporate treasury
securities from client money. Corporate borrowings are still subtracted.

Other financial companies, where that split is not visible, get no cash or
debt bridge. Customer deposits are operating items, not surplus cash.

Terminal growth does not exceed the risk-free rate. The discount rate uses a
sector beta (relevered, bounded 0.6–1.6) and a WACC sanity band, not Yahoo's
raw beta. Banks, insurers, and exchanges are valued with a dividend discount
model and justified price-to-book instead of FCFF.
"""

import yfinance as yf
import numpy as np

from app.services.symbols import normalize_symbol
from app.services.valuation import (
    STAGE1_MAX,
    anchor_stage1_growth,
    bound_discount_rate,
    cross_check,
    financial_prices,
    implied_pb_growth,
    match_sector,
    multiples_price,
    reverse_ddm_growth,
    reverse_fcff_growth,
    sector_beta,
)

# Near-term forecast caps. One-year Yahoo growth rates are not a five-year
# forecast; the blend itself is also capped so a single spike cannot set
# the whole explicit period (the old ceiling was 35%).
ONE_YEAR_GROWTH_CAP = 0.15
NEAR_TERM_GROWTH_CAP = 0.20


class DCFModel:
    MARKET_PARAMS = {
        "US": {"rf": 0.043, "erp": 0.055, "tax": 0.21, "tg": 0.035},
        "HK": {"rf": 0.028, "erp": 0.065, "tax": 0.165, "tg": 0.040},
        "TW": {"rf": 0.015, "erp": 0.060, "tax": 0.20, "tg": 0.030},
        "CRYPTO": {"rf": 0.043, "erp": 0.150, "tax": 0.00, "tg": 0.030},
    }

    def calculate(self, symbol, market="US"):
        try:
            mkt = (market or "US").upper()
            ticker = normalize_symbol(symbol, mkt)
            stock = yf.Ticker(ticker)
            info = stock.info or {}

            price = info.get("currentPrice") or info.get("regularMarketPrice") or 0
            shares = info.get("sharesOutstanding") or 0
            if not price or not shares:
                return {"error": "No price/shares data"}

            quote_ccy = (info.get("currency") or "USD").upper()
            fin_ccy = (info.get("financialCurrency") or quote_ccy).upper()
            # Discount-rate inputs have to match the currency the cash flows are in.
            # 0388.HK typed under the US dropdown is still an HKD stock.
            p = assumption_params(mkt, quote_ccy)
            fx_rate, fx_note, fx_error = self._fx_rate(fin_ccy, quote_ccy)
            if fx_error:
                return {"error": fx_error}

            cs = _currency_symbol(quote_ccy)
            sector = match_sector(info.get("sector"), info.get("industry"))
            financial = sector["model"] == "financial"
            tax = p["tax"]

            hist = self._fcf_history(stock)
            interest_by_year = self._interest_by_year(stock)
            for row in hist:
                interest = interest_by_year.get(row["year"])
                firm_cash = to_fcff(row["fcf"], interest, tax, financial)
                row["fcf"] = convert_to_quote(firm_cash, fin_ccy, quote_ccy, fx_rate)
            hist = [row for row in hist if row["fcf"] is not None]
            hist.sort(key=lambda row: row["year"])
            fcf, fcf_base, fcf_note, confidence = _choose_base_fcf(hist, info, fin_ccy, quote_ccy, fx_rate)

            bs_cash, sti, bs_debt = self._balance_sheet_cash_debt(stock)
            cfs_cash = self._cfs_end_cash(stock)
            info_cash = info.get("totalCash") or 0
            reported_debt = bs_debt if bs_debt is not None else info.get("totalDebt")
            bridge = select_cash_bridge(
                bs_cash=_fx(bs_cash, fin_ccy, quote_ccy, fx_rate),
                bs_short_term_investments=_fx(sti, fin_ccy, quote_ccy, fx_rate),
                cfs_end_cash=_fx(cfs_cash, fin_ccy, quote_ccy, fx_rate),
                total_debt=_fx(reported_debt, fin_ccy, quote_ccy, fx_rate),
                info_total_cash=_fx(info_cash, fin_ccy, quote_ccy, fx_rate),
                is_financial=financial or is_financial_company(info.get("sector"), info.get("industry")),
            )

            market_cap = price * shares
            beta, beta_note = sector_beta(
                sector["unlevered_beta"], bridge["debt"], market_cap, tax, financial, info.get("beta")
            )
            ke_raw, _, _ = cost_of_equity(p["rf"], beta, p["erp"])
            ke, ke_bound_note = bound_discount_rate(ke_raw, p["rf"], "Cost of equity")

            latest_interest, interest_year = _latest_interest(interest_by_year)
            kd, kd_note = cost_of_debt(latest_interest, reported_debt, p["rf"], interest_year)
            wacc_raw, equity_weight, debt_weight = weighted_average_cost(
                ke, kd, bridge["debt"], market_cap, tax
            )
            wacc, wacc_note = bound_discount_rate(wacc_raw, p["rf"], "WACC")

            cagr = self._revenue_cagr(stock)
            consensus = self._consensus_growth(stock)
            g_high, growth_note = anchor_stage1_growth(cagr, consensus, sector["default_growth"])

            book = info.get("bookValue")
            roe = info.get("returnOnEquity")
            dividend = info.get("dividendRate") or 0
            valuation = None
            pb_price = ddm_price = None
            pb_multiple = None

            if financial:
                discount = ke
                discount_name = "Cost of equity"
                tg, tg_note = choose_terminal_growth(p["tg"], p["rf"], discount)
                model_price, pb_price, ddm_price, pb_multiple = financial_prices(
                    book, roe, dividend, g_high, tg, discount
                )
                if not model_price:
                    return {"error": "No dividend or book value for a financials valuation"}
                method = (
                    f"{sector['label']}: dividend discount model and justified P/B "
                    "(ROE − g) / (Ke − g). FCFF is not used for banks, insurers, or exchanges."
                )
                kd_display = "n/a (operating item; not used)"
                wacc_display = _pct(wacc, 2) + " (not used)"
                kd_detail = (
                    "Not used. Interest is an operating cost for this financial company. "
                    "The value is a dividend discount and a justified price-to-book at the cost of equity."
                )
                sens = _financial_sensitivity(
                    book, roe, dividend, g_high, tg, discount, p["rf"]
                )
            else:
                if not fcf_base or fcf_base <= 0:
                    return {"error": "No positive FCF"}
                discount = wacc
                discount_name = "WACC"
                tg, tg_note = choose_terminal_growth(p["tg"], p["rf"], discount)
                valuation = project_equity_value(
                    fcf_base, g_high, tg, discount, bridge["cash"], bridge["debt"], shares
                )
                if valuation is None or valuation["target_price"] <= 0:
                    return {"error": "Negative DCF value"}
                model_price = valuation["target_price"]
                method = "FCFF discounted at WACC. Equity value = enterprise value + cash − debt."
                kd_display = _pct(kd, 2)
                wacc_display = _pct(wacc, 2)
                kd_detail = kd_note
                sens = sensitivity_table(
                    fcf_base, g_high, tg, discount, bridge["cash"], bridge["debt"], shares
                )

            ebitda = info.get("ebitda")
            if ebitda:
                ebitda = convert_to_quote(ebitda, fin_ccy, quote_ccy, fx_rate)
            mult_price, pe_price, ev_price = multiples_price(
                info.get("trailingEps"),
                None if financial else ebitda,
                bridge["cash"],
                bridge["debt"],
                shares,
                sector["pe"],
                sector["ev_ebitda"],
            )
            check = cross_check(model_price, mult_price, price)
            target = check["blended"] if check["warning"] else model_price
            upside = ((target - price) / price) * 100
            verdict = _verdict(upside)

            bear, bull = _scenarios(
                financial, fcf_base, g_high, tg, discount, bridge, shares,
                book, roe, dividend, p["rf"],
            )
            if financial:
                implied = reverse_ddm_growth(price, dividend, tg, discount)
                if implied is None:
                    implied = implied_pb_growth(price, book, roe, discount)
            else:
                implied = reverse_fcff_growth(
                    price, fcf_base, tg, discount, bridge["cash"], bridge["debt"], shares, project_equity_value
                )
            if implied is None:
                reverse_note = "The current price implies stage-1 growth outside −5% to 25% under these assumptions."
                reverse_text = "outside −5% to 25%"
            else:
                reverse_text = _pct(implied)
                reverse_note = f"The current price implies stage-1 growth of about {_pct(implied)}."

            net_income = None
            eps = info.get("trailingEps")
            if eps and shares:
                net_income = eps * shares
            implied_pe = (model_price * shares / net_income) if net_income else None
            implied_ebitda = None
            if ebitda and not financial:
                ev_model = model_price * shares - bridge["net_cash"]
                if ev_model > 0:
                    implied_ebitda = ev_model / ebitda

            growth_path = (
                f"Years 1–5 at {_pct(g_high)}; years 6–10 fade in a straight line to terminal {_pct(tg)}. "
                f"{growth_note}"
            )
            net_cash = bridge["net_cash"]
            share_text = f"{shares / 1e6:,.1f}M" if shares >= 1e6 else f"{shares:,.0f}"
            assumptions = {
                "method": method,
                "sector": sector["label"],
                "risk_free": _pct(p["rf"]),
                "beta": f"{beta:.2f}",
                "beta_note": beta_note,
                "yahoo_beta": f"{float(info.get('beta')):.2f}" if info.get("beta") is not None else "n/a",
                "erp": _pct(p["erp"]),
                "cost_of_equity": _pct(ke, 2),
                "cost_of_equity_note": ke_bound_note,
                "cost_of_debt": kd_display,
                "cost_of_debt_note": kd_detail,
                "wacc": wacc_display,
                "wacc_note": wacc_note,
                "discount_rate": f"{_pct(discount, 2)} {discount_name}",
                "growth_path": growth_path,
                "growth_high": _pct(g_high),
                "terminal_growth": _pct(tg),
                "terminal_growth_note": tg_note,
                "base_fcf": _money(cs, fcf_base) if fcf_base else "n/a",
                "net_cash": _money(cs, net_cash),
                "shares": share_text,
                "currency": quote_ccy,
                "fx_note": fx_note or "",
                "cash_note": bridge["note"] if not financial else "Book value already includes corporate cash, so it is not added again.",
                "fcf_note": fcf_note if not financial else "",
                "tax": _pct(tax),
                "years": 10,
                "model_price": f"{cs}{model_price:,.2f}",
                "roe": _pct(roe) if roe is not None else "n/a",
                "book_value": f"{cs}{book:,.2f}" if book else "n/a",
                "dividend": f"{cs}{dividend:,.2f}" if dividend else "n/a",
                "justified_pb": f"{pb_multiple:.2f}x" if pb_multiple else "n/a",
                "implied_growth": reverse_text,
                "scenarios": f"Bear {cs}{bear:,.2f} / Base {cs}{model_price:,.2f} / Bull {cs}{bull:,.2f}" if bear and bull else "",
            }

            football = _football_field(bear, model_price, bull, mult_price, check, price)
            if pb_price:
                football.insert(1, {"label": "Justified P/B", "low": round(pb_price, 2), "high": round(pb_price, 2)})
            if ddm_price:
                football.insert(2 if pb_price else 1, {"label": "Dividend discount", "low": round(ddm_price, 2), "high": round(ddm_price, 2)})
            components = _components(cs, valuation, bridge, net_cash, share_text)

            return {
                "current_price": round(price, 2),
                "target_price": round(target, 2),
                "model_price": round(model_price, 2),
                "upside": f"{upside:+.1f}%",
                "verdict": verdict,
                "currency": cs,
                "currency_code": quote_ccy,
                "ticker": ticker,
                "headline": "Blended value" if check["warning"] else "Intrinsic value",
                "growth_analysis": {"blended": _pct(g_high), "signals": []},
                "fcf_history": {
                    "current": _money(cs, fcf) if fcf is not None else "n/a",
                    "base_used": _money(cs, fcf_base) if fcf_base else "n/a",
                    "note": fcf_note,
                    "confidence": confidence,
                    "data": [{"year": row.get("year", "?"), "fcf": _money(cs, row["fcf"])} for row in hist],
                },
                "wacc_detail": {
                    "wacc": wacc_display,
                    "cost_of_equity": _pct(ke, 2),
                    "cost_of_debt": kd_display,
                    "beta": round(beta, 2),
                    "risk_free": _pct(p["rf"]),
                    "erp": _pct(p["erp"]),
                    "debt_weight": _pct(debt_weight),
                    "equity_weight": _pct(equity_weight),
                    "discount_rate": _pct(discount, 2),
                    "discount_rate_name": discount_name,
                },
                "projections": _projection_rows(valuation),
                "components": components,
                "assumptions": assumptions,
                "sensitivity": sens,
                "scenarios": {
                    "bear": round(bear, 2) if bear else None,
                    "base": round(model_price, 2),
                    "bull": round(bull, 2) if bull else None,
                },
                "reverse_dcf": {"implied_growth": reverse_text, "note": reverse_note},
                "cross_check": {
                    "model_price": round(model_price, 2),
                    "multiples_price": round(mult_price, 2) if mult_price else None,
                    "pe_price": round(pe_price, 2) if pe_price else None,
                    "ev_ebitda_price": round(ev_price, 2) if ev_price else None,
                    "pb_price": round(pb_price, 2) if pb_price else None,
                    "ddm_price": round(ddm_price, 2) if ddm_price else None,
                    "market_price": round(price, 2),
                    "implied_pe": round(implied_pe, 1) if implied_pe else None,
                    "sector_pe": sector["pe"],
                    "implied_ev_ebitda": round(implied_ebitda, 1) if implied_ebitda else None,
                    "sector_ev_ebitda": sector["ev_ebitda"],
                    "warning": check["warning"],
                    "warning_text": check["warning_text"],
                    "blended": round(check["blended"], 2) if check["blended"] else None,
                    "range_low": round(check["low"], 2) if check["low"] else None,
                    "range_high": round(check["high"], 2) if check["high"] else None,
                },
                "football_field": football,
            }
        except Exception as e:
            return {"error": f"DCF failed: {str(e)}"}

    def _fx_rate(self, financial_currency, quote_currency):
        fin = (financial_currency or quote_currency).upper()
        quote = (quote_currency or fin).upper()
        if fin == quote:
            return 1.0, "", None
        rate = fetch_fx_rate(fin, quote)
        if rate is None or rate <= 0:
            return None, "", f"Could not convert {fin} financials into {quote}"
        note = f"Financials reported in {fin}, converted to {quote} at {rate:.4f}."
        return rate, note, None

    def _fcf_history(self, stock):
        hist = []
        cf = _safe_frame(lambda: stock.cashflow)
        if cf is None:
            return hist
        fcf_label = _find_row(cf, lambda label: "free cash flow" in label)
        ocf_label = _find_row(cf, lambda label: "operating cash flow" in label and "free" not in label)
        capex_label = _find_row(cf, lambda label: "capital expenditure" in label)
        use = fcf_label or ocf_label
        if use is None:
            return hist
        for year, value in _yearly_values(cf, use):
            if fcf_label is not None:
                hist.append({"year": year, "fcf": value})
            else:
                capex = 0.0
                if capex_label is not None:
                    capex_value = _value_in_year(cf, capex_label, year)
                    if capex_value is not None:
                        capex = abs(capex_value)
                hist.append({"year": year, "fcf": value - capex})
        return hist

    def _interest_by_year(self, stock):
        fin = _safe_frame(lambda: stock.financials)
        if fin is None:
            return {}
        label = _find_row(fin, lambda name: name == "interest expense")
        if label is None:
            return {}
        return {year: value for year, value in _yearly_values(fin, label)}

    def _balance_sheet_cash_debt(self, stock):
        bs = _safe_frame(lambda: stock.balance_sheet)
        if bs is None:
            return None, None, None
        cash_label = _find_row(bs, lambda label: label == "cash and cash equivalents")
        sti_label = _find_row(bs, lambda label: label == "other short term investments")
        debt_label = _find_row(bs, lambda label: label == "total debt")
        cash = _latest_value(bs, cash_label) if cash_label else None
        sti = _latest_value(bs, sti_label) if sti_label else None
        if debt_label is not None:
            debt = _latest_value(bs, debt_label)
        else:
            long_label = _find_row(bs, lambda label: label == "long term debt and capital lease obligation")
            current_label = _find_row(bs, lambda label: label == "current debt and capital lease obligation")
            long_debt = _latest_value(bs, long_label) if long_label else None
            current_debt = _latest_value(bs, current_label) if current_label else None
            if long_debt is None and current_debt is None:
                debt = None
            else:
                debt = (long_debt or 0) + (current_debt or 0)
        return cash, sti, debt

    def _cfs_end_cash(self, stock):
        cf = _safe_frame(lambda: stock.cashflow)
        if cf is None:
            return None
        label = _find_row(cf, lambda name: name == "end cash position")
        if label is None:
            return None
        return _latest_value(cf, label)

    def _near_term_growth(self, stock, info, hist, market_cap):
        signals = []
        positive = [row for row in hist if row["fcf"] > 0]
        if len(positive) >= 3:
            yoy = []
            for i in range(1, len(positive)):
                prev = positive[i - 1]["fcf"]
                if prev > 0:
                    yoy.append(positive[i]["fcf"] / prev - 1)
            if yoy:
                med = float(np.median(yoy))
                med = max(-0.20, min(med, 0.25))
                weight = 1.2 if med > 0 else 0.3
                signals.append(("FCF growth (median YoY)", med, weight))

        revenue = info.get("revenueGrowth")
        if revenue is not None and -0.5 < revenue < 2.0:
            signals.append(("Revenue growth (1-year, capped)", clamp_one_year_growth(revenue), 1.0))
        earnings = info.get("earningsGrowth")
        if earnings is not None and -0.5 < earnings < 2.0:
            signals.append(("Earnings growth (1-year, capped)", clamp_one_year_growth(earnings), 1.0))

        roe = info.get("returnOnEquity")
        payout = info.get("payoutRatio")
        if roe and roe > 0 and payout and 0 < payout < 1:
            sustainable = roe * (1 - payout)
            if 0 < sustainable < 0.35:
                signals.append(("Sustainable growth", sustainable, 0.7))

        revenue_cagr = self._revenue_cagr(stock)
        if revenue_cagr is not None:
            signals.append(("Revenue CAGR (history)", revenue_cagr, 1.0))

        buyback = self._buyback_yield(stock, market_cap)
        if buyback is not None and buyback > 0.005:
            signals.append(("Buyback yield", min(buyback, 0.06), 0.8))

        if not signals:
            return 0.05, "No growth history; near-term growth set to 5%.", signals

        total_weight = sum(item[2] for item in signals)
        blended = sum(item[1] * item[2] for item in signals) / total_weight
        positives = [item[1] for item in signals if item[1] > 0]
        if positives:
            blended = min(blended, float(np.median(positives)) * 1.5)
        capped = clamp_forecast_growth(blended)
        note = (
            "One-year revenue and earnings growth enter the blend capped at 15%. "
            "The blend itself is floored at 0% and capped at 20%."
        )
        return capped, note, signals

    def _consensus_growth(self, stock):
        """Next-year analyst growth, preferring revenue estimates over earnings."""
        for loader in (lambda: stock.revenue_estimate, lambda: stock.earnings_estimate):
            frame = _safe_frame(loader)
            if frame is None or "growth" not in getattr(frame, "columns", []):
                continue
            for key in ("+1y", "0y"):
                if key not in frame.index:
                    continue
                value = frame.loc[key, "growth"]
                if _missing(value):
                    continue
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return None

    def _revenue_cagr(self, stock):
        fin = _safe_frame(lambda: stock.financials)
        if fin is None:
            return None
        label = _find_row(fin, lambda name: "total revenue" in name or name == "operating revenue")
        if label is None:
            return None
        values = [value for _, value in _yearly_values(fin, label) if value > 0]
        if len(values) < 3:
            return None
        periods = len(values) - 1
        cagr = (values[-1] / values[0]) ** (1 / periods) - 1
        return max(-0.10, min(cagr, 0.25))

    def _buyback_yield(self, stock, market_cap):
        bs = _safe_frame(lambda: stock.balance_sheet)
        if bs is None or not market_cap:
            return None
        label = _find_row(bs, _is_share_count_label)
        if label is None:
            return None
        counts = [value for _, value in _yearly_values(bs, label) if value > 0]
        if len(counts) < 2:
            return None
        newest, oldest = counts[-1], counts[0]
        if oldest <= newest:
            return None
        return 1 - (newest / oldest) ** (1 / (len(counts) - 1))


def is_financial_company(sector, industry) -> bool:
    sector_l = (sector or "").lower()
    industry_l = (industry or "").lower()
    if "financial" in sector_l:
        return True
    markers = ("bank", "insurance", "capital markets", "asset management", "exchange", "broker", "credit service")
    return any(marker in industry_l for marker in markers)


def convert_to_quote(amount, financial_currency, quote_currency, rate):
    """Scale a reported amount into the quote currency.

    ``rate`` is units of quote currency per one unit of reporting currency.
    Same-currency amounts are returned unchanged and do not need a rate.
    """
    if amount is None:
        return None
    fin = (financial_currency or quote_currency or "").upper()
    quote = (quote_currency or fin).upper()
    if fin == quote:
        return float(amount)
    if rate is None or rate <= 0:
        raise ValueError(f"No FX rate to convert {fin} to {quote}")
    return float(amount) * float(rate)


def fetch_fx_rate(from_currency, to_currency):
    pair = f"{from_currency.upper()}{to_currency.upper()}=X"
    try:
        hist = yf.Ticker(pair).history(period="5d")
    except Exception:
        return None
    if hist is None or hist.empty:
        return None
    close = hist["Close"].dropna()
    if close.empty:
        return None
    return float(close.iloc[-1])


def to_fcff(fcf, interest_expense, tax_rate, financial):
    """FCFF = equity-type FCF + after-tax interest. Financials are left unchanged."""
    if fcf is None:
        return None
    if financial or not interest_expense or interest_expense <= 0:
        return float(fcf)
    tax = 0.0 if tax_rate is None else min(max(float(tax_rate), 0.0), 0.5)
    return float(fcf) + float(interest_expense) * (1 - tax)


def _scenarios(
    financial, fcf_base, g_high, tg, discount, bridge, shares, book, roe, dividend, risk_free
):
    def price_for(growth, disc, terminal):
        terminal = min(float(terminal), float(risk_free), disc - 0.015)
        terminal = max(0.0, terminal)
        if disc <= terminal:
            return None
        if financial:
            value, _, _, _ = financial_prices(book, roe, dividend, growth, terminal, disc)
            return value
        if not fcf_base:
            return None
        result = project_equity_value(
            fcf_base, growth, terminal, disc, bridge["cash"], bridge["debt"], shares
        )
        return result["target_price"] if result else None

    bear_disc, _ = bound_discount_rate(discount + 0.0075, risk_free, "Discount")
    bull_disc, _ = bound_discount_rate(max(discount - 0.0075, 0.01), risk_free, "Discount")
    bear = price_for(max(0.0, g_high - 0.02), bear_disc, tg - 0.005)
    bull = price_for(min(STAGE1_MAX, g_high + 0.02), bull_disc, tg + 0.005)
    return bear, bull


def _financial_sensitivity(book, roe, dividend, g_high, tg, discount, risk_free):
    columns = [_pct(tg + shift) for shift in (-0.01, -0.005, 0.0, 0.005, 0.01)]
    rows = []
    for rate_shift in (-0.02, -0.01, 0.0, 0.01, 0.02):
        rate = discount + rate_shift
        values = []
        for growth_shift in (-0.01, -0.005, 0.0, 0.005, 0.01):
            terminal = tg + growth_shift
            if rate <= terminal + 0.005:
                values.append("N/A")
                continue
            value, _, _, _ = financial_prices(book, roe, dividend, g_high, terminal, rate)
            values.append(round(value, 2) if value and value > 0 else "N/A")
        rows.append({"discount": _pct(rate, 1), "values": values})
    return {"columns": columns, "rows": rows}


def _football_field(bear, base, bull, multiples, check, market):
    rows = []
    if bear and bull:
        rows.append({
            "label": "Bear–bull",
            "low": round(min(bear, bull), 2),
            "high": round(max(bear, bull), 2),
        })
    rows.append({"label": "Base model", "low": round(base, 2), "high": round(base, 2)})
    if multiples:
        rows.append({"label": "Sector multiples", "low": round(multiples, 2), "high": round(multiples, 2)})
    if check["warning"]:
        rows.append({
            "label": "Blended range",
            "low": round(check["low"], 2),
            "high": round(check["high"], 2),
        })
    rows.append({"label": "Market", "low": round(market, 2), "high": round(market, 2)})
    return rows


def _projection_rows(valuation):
    if not valuation:
        return []
    rows = valuation["projections"][:5] + [valuation["projections"][-1]]
    return [
        {
            "year": row["year"],
            "fcf": round(row["fcf"]),
            "growth": round(row["growth"] * 100, 1),
            "pv": round(row["pv"]),
        }
        for row in rows
    ]


def _components(cs, valuation, bridge, net_cash, share_text):
    if not valuation:
        return {
            "pv_fcf": "n/a",
            "terminal_value": "n/a",
            "pv_terminal": "n/a",
            "enterprise_value": "n/a",
            "cash": _money(cs, bridge["cash"]),
            "debt": _money(cs, bridge["debt"]),
            "equity_value": "n/a",
            "shares": share_text,
            "net_cash": _money(cs, net_cash),
            "terminal_pct": "n/a",
        }
    enterprise = valuation["enterprise_value"]
    return {
        "pv_fcf": _money(cs, valuation["pv_explicit"]),
        "terminal_value": _money(cs, valuation["terminal_value"]),
        "pv_terminal": _money(cs, valuation["pv_terminal"]),
        "enterprise_value": _money(cs, enterprise),
        "cash": _money(cs, bridge["cash"]),
        "debt": _money(cs, bridge["debt"]),
        "equity_value": _money(cs, valuation["equity_value"]),
        "shares": share_text,
        "net_cash": _money(cs, net_cash),
        "terminal_pct": (
            f"{valuation['pv_terminal'] / enterprise * 100:.0f}%" if enterprise > 0 else "N/A"
        ),
    }


def cost_of_equity(risk_free, beta, erp):
    """Reported beta is used as-is. A missing beta falls back to 1.0."""
    if beta is None or _missing(beta):
        used = 1.0
        note = "Beta was not reported; 1.0 was used."
    else:
        used = float(beta)
        if used < 0.5:
            note = "Reported beta is below 0.5 and is used as reported (no floor)."
        else:
            note = "Reported beta, not floored or capped."
    return risk_free + used * erp, used, note


def assumption_params(market, quote_currency):
    """Market rates follow the quote currency when the dropdown disagrees with it.

    Crypto keeps its own equity premium. The dropdown still applies when the
    quote currency is the one that market uses.
    """
    market = (market or "US").upper()
    if market == "CRYPTO":
        return DCFModel.MARKET_PARAMS["CRYPTO"]
    currency_market = {"HKD": "HK", "TWD": "TW", "USD": "US"}.get((quote_currency or "").upper())
    if currency_market and currency_market != market:
        return DCFModel.MARKET_PARAMS[currency_market]
    return DCFModel.MARKET_PARAMS.get(market, DCFModel.MARKET_PARAMS["US"])


def cost_of_debt(interest_expense, debt, risk_free, interest_year=None):
    if interest_expense and debt and debt > 0 and interest_expense > 0:
        rate = float(interest_expense) / float(debt)
        if 0 < rate < 0.15:
            year = f"{interest_year} " if interest_year else ""
            return rate, f"{year}interest expense divided by the latest balance-sheet debt."
    return risk_free + 0.015, "Risk-free rate plus 1.5% (interest expense missing or not a financing rate)."


def weighted_average_cost(cost_of_equity_rate, cost_of_debt_rate, debt, market_cap, tax):
    """Unclamped WACC. No 6–12% band."""
    debt = debt or 0
    market_cap = market_cap or 0
    if debt > 0 and market_cap > 0:
        weight_debt = debt / (debt + market_cap)
        weight_equity = 1 - weight_debt
        wacc = weight_equity * cost_of_equity_rate + weight_debt * cost_of_debt_rate * (1 - tax)
        return wacc, weight_equity, weight_debt
    return cost_of_equity_rate, 1.0, 0.0


def choose_terminal_growth(market_tg, risk_free, discount_rate):
    """Terminal growth does not exceed the risk-free rate.

    It is also held 1.5 percentage points under the discount rate so the
    Gordon growth term stays defined. There is no 2% floor.
    """
    tg = min(float(market_tg), float(risk_free))
    reasons = []
    if market_tg > risk_free:
        reasons.append(
            f"lowered from the {market_tg * 100:.1f}% market default so it does not exceed "
            f"the {risk_free * 100:.1f}% risk-free rate"
        )
    spread_cap = float(discount_rate) - 0.015
    if tg > spread_cap:
        reasons.append(
            f"held to {max(spread_cap, 0) * 100:.1f}% so it stays 1.5 percentage points under the discount rate"
        )
        tg = spread_cap
    if tg < 0:
        tg = 0.0
        reasons.append("floored at 0%")
    if not reasons:
        reasons.append(
            f"the {market_tg * 100:.1f}% market default, which does not exceed "
            f"the {risk_free * 100:.1f}% risk-free rate"
        )
    return tg, "Terminal growth is " + "; ".join(reasons) + "."


def clamp_one_year_growth(rate):
    return max(-0.20, min(float(rate), ONE_YEAR_GROWTH_CAP))


def clamp_forecast_growth(rate):
    return max(0.0, min(float(rate), NEAR_TERM_GROWTH_CAP))


def select_cash_bridge(
    *,
    bs_cash,
    bs_short_term_investments,
    cfs_end_cash,
    total_debt,
    info_total_cash,
    is_financial,
):
    """Choose the cash and debt that belong to shareholders.

    See the module docstring for the HKEX / clearing-house case.
    """
    bs_cash_v = bs_cash or 0
    sti = bs_short_term_investments or 0
    debt = total_debt or 0

    clearing_split = (
        cfs_end_cash is not None
        and cfs_end_cash > 0
        and bs_cash_v > 0
        and cfs_end_cash < 0.5 * bs_cash_v
    )
    if clearing_split:
        cash = float(cfs_end_cash)
        note = (
            "Corporate cash is the cash-flow statement balance, not balance-sheet cash. "
            "Balance-sheet cash includes client margin, clearing-house funds and other restricted money "
            "that the cash flow statement excludes (HKEX's own definition of corporate cash and cash "
            "equivalents, after the skin-in-the-game reserve). Short-term investments are not added, "
            "because they are not split between corporate treasury and client funds. "
            f"Balance-sheet cash was {_plain(bs_cash_v)}; cash-flow cash used is {_plain(cash)}."
        )
        return _bridge(cash, debt, "corporate_cash_ex_client_funds", note)

    if is_financial:
        note = (
            "Financial company and no separate corporate-cash figure was found. "
            "Customer cash and deposits are operating items, so they are not added and not subtracted. "
            "Equity value is the present value of equity free cash flow only."
        )
        return _bridge(0, 0, "financial_no_bridge", note)

    if bs_cash_v > 0 or sti > 0:
        cash = bs_cash_v + sti
        note = (
            "Surplus cash is cash and cash equivalents plus short-term investments. "
            "Restricted cash is excluded. Debt is balance-sheet debt from the same statement."
        )
        return _bridge(cash, debt, "cash_and_sti", note)

    if info_total_cash:
        note = (
            "Balance-sheet cash was unavailable, so reported total cash was used. "
            "That figure can include restricted balances."
        )
        return _bridge(float(info_total_cash), debt, "info_total_cash", note)

    return _bridge(0, debt, "none", "No cash balance was reported.")


def project_equity_value(fcf_base, g_high, terminal_growth, discount_rate, cash, debt, shares, years=10):
    """Full explicit forecast plus terminal value.

    Years 1–5 grow at ``g_high``. Years 6–10 fade in a straight line to
    ``terminal_growth``. Every year is discounted at ``discount_rate``.
    Returns None when the terminal value is undefined or shares are missing.
    """
    if shares is None or shares <= 0:
        return None
    if discount_rate <= terminal_growth:
        return None

    running = float(fcf_base)
    pv_explicit = 0.0
    projections = []
    for year in range(1, years + 1):
        if year <= 5:
            growth = g_high
        else:
            fade = (year - 5) / 5.0
            growth = g_high + (terminal_growth - g_high) * fade
        running = running * (1 + growth)
        present = running / ((1 + discount_rate) ** year)
        pv_explicit += present
        projections.append({"year": year, "fcf": running, "growth": growth, "pv": present})

    last_fcf = projections[-1]["fcf"]
    terminal_value = last_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_terminal = terminal_value / ((1 + discount_rate) ** years)
    enterprise_value = pv_explicit + pv_terminal
    equity_value = enterprise_value + (cash or 0) - (debt or 0)
    return {
        "projections": projections,
        "pv_explicit": pv_explicit,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "target_price": equity_value / shares,
    }


def sensitivity_table(fcf_base, g_high, terminal_growth, discount_rate, cash, debt, shares, years=10):
    """Recompute the full DCF at each discount-rate and terminal-growth pair.

    The explicit forecast is rebuilt for every cell. Terminal growth changes
    the fade in years 6–10, and the discount rate changes every present value.
    """
    columns = []
    growth_shifts = (-0.01, -0.005, 0.0, 0.005, 0.01)
    for shift in growth_shifts:
        columns.append(_pct(terminal_growth + shift))

    rows = []
    for rate_shift in (-0.02, -0.01, 0.0, 0.01, 0.02):
        rate = discount_rate + rate_shift
        values = []
        for growth_shift in growth_shifts:
            growth = terminal_growth + growth_shift
            if rate <= growth + 0.005:
                values.append("N/A")
                continue
            result = project_equity_value(fcf_base, g_high, growth, rate, cash, debt, shares, years)
            if result is None or result["target_price"] <= 0:
                values.append("N/A")
            else:
                values.append(round(result["target_price"], 2))
        rows.append({"discount": _pct(rate, 1), "values": values})
    return {"columns": columns, "rows": rows}


def _choose_base_fcf(hist, info, fin_ccy, quote_ccy, fx_rate):
    positive = [row for row in hist if row["fcf"] > 0]
    if positive:
        latest = hist[-1]["fcf"]
        # Include negative years. Dropping them treats a real capex year as if
        # it did not happen (Alibaba's latest free cash flow is negative).
        recent = hist[-5:]
        if len(recent) >= 2:
            base = float(np.median([row["fcf"] for row in recent]))
            if base <= 0:
                return None, None, "Median free cash flow is not positive.", "low"
            confidence = "high" if len(recent) >= 3 else "medium"
            current = latest
            deviation = abs(current - base) / base if base else 0
            if latest <= 0:
                note = (
                    f"Latest year is not positive and is included in the {len(recent)}-year median."
                )
            elif deviation > 0.30:
                note = (
                    f"Using the {len(recent)}-year median. "
                    f"The latest year is {deviation * 100:.0f}% away from that median."
                )
            else:
                note = f"Using the {len(recent)}-year median free cash flow."
            return current, base, note, confidence
        current = positive[-1]["fcf"]
        return current, current, "Limited history (single year).", "low"

    ttm = info.get("freeCashflow")
    if ttm and ttm > 0:
        converted = convert_to_quote(ttm, fin_ccy, quote_ccy, fx_rate)
        return converted, converted, "No multi-year statement. Using trailing free cash flow.", "low"
    operating = info.get("operatingCashflow") or 0
    capex = abs(info.get("capitalExpenditures") or 0)
    if operating - capex > 0:
        converted = convert_to_quote(operating - capex, fin_ccy, quote_ccy, fx_rate)
        return converted, converted, "No statement history. Using trailing operating cash flow minus capex.", "low"
    return None, None, "", "low"


def _bridge(cash, debt, treatment, note):
    return {
        "cash": cash,
        "debt": debt,
        "net_cash": cash - debt,
        "treatment": treatment,
        "note": note,
    }


def _fx(amount, fin_ccy, quote_ccy, rate):
    if amount is None:
        return None
    return convert_to_quote(amount, fin_ccy, quote_ccy, rate)


def _latest_interest(interest_by_year):
    if not interest_by_year:
        return None, None
    for year in sorted(interest_by_year, reverse=True):
        value = interest_by_year[year]
        if value and value > 0:
            return value, year
    return None, None


def _verdict(upside):
    if upside > 30:
        return "Strongly Undervalued"
    if upside > 10:
        return "Undervalued"
    if upside > -10:
        return "Fairly Valued"
    if upside > -30:
        return "Overvalued"
    return "Strongly Overvalued"


def _currency_symbol(code):
    return {"HKD": "HK$", "TWD": "NT$", "USD": "$", "CNY": "CN¥", "EUR": "€", "JPY": "¥", "GBP": "£"}.get(code, "")


def _pct(rate, digits=1):
    return f"{rate * 100:.{digits}f}%"


def _money(symbol, amount):
    return f"{symbol}{amount:,.0f}"


def _plain(amount):
    return f"{amount:,.0f}"


def _missing(value):
    if value is None:
        return True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    return number != number


def _safe_frame(loader):
    try:
        frame = loader()
    except Exception:
        return None
    if frame is None or getattr(frame, "empty", True):
        return None
    return frame


def _is_share_count_label(name):
    """Share count rows only. Book-equity lines such as 'common stock equity' are not counts."""
    if "equity" in name or "dividend" in name:
        return False
    return (
        "ordinary shares number" in name
        or "share issued" in name
        or "common stock shares" in name
    )


def _norm_label(label):
    return " ".join(str(label).lower().replace("_", " ").split())


def _find_row(frame, predicate):
    for label in frame.index:
        if predicate(_norm_label(label)):
            return label
    return None


def _yearly_values(frame, label):
    """(year, value) pairs, oldest year first, skipping blanks."""
    pairs = []
    for column in frame.columns:
        value = frame.loc[label, column]
        if _missing(value):
            continue
        pairs.append((str(column)[:4], float(value)))
    pairs.sort(key=lambda item: item[0])
    return pairs


def _value_in_year(frame, label, year):
    for column in frame.columns:
        if str(column)[:4] != str(year):
            continue
        value = frame.loc[label, column]
        if _missing(value):
            return None
        return float(value)
    return None


def _latest_value(frame, label):
    values = _yearly_values(frame, label)
    if not values:
        return None
    return values[-1][1]
