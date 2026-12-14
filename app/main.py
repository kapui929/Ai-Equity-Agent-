import asyncio
import json
import yfinance as yf
from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# 導入 AI 與 DCF 服務
from app.services.ai_analyst import AIAnalyst
from app.services.dcf_model import DCFModel
from app.services.symbols import normalize_symbol
from app.services.trend_score import get_trend_score

app = FastAPI()
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# 初始化服務
analyst = AIAnalyst()
dcf_engine = DCFModel()

@app.get("/")
def index():
    return FileResponse("app/static/index.html")

# ==========================================
# 評分邏輯函數 (負責驅動前端的 UI 面板)
# ==========================================
def _get_roic(tk, info):
    """
    Post-tax return on invested capital, used as a cross-check against ROE.
    Heavy buybacks shrink the equity base (ROE's denominator) without a
    matching improvement in operating returns, which can make ROE look far
    better than the business actually performs -- ROIC isn't affected by
    that distortion since invested capital includes debt and excludes the
    buyback-driven equity contraction.
    """
    try:
        fin = tk.financials
        if fin is None or fin.empty:
            return None
        ebit = tax_rate = None
        for lbl in fin.index:
            ll = str(lbl).lower()
            if ll == "ebit":
                ebit = fin.loc[lbl].iloc[0]
            elif "tax rate for calcs" in ll:
                tax_rate = fin.loc[lbl].iloc[0]
        if ebit is None or ebit != ebit:  # NaN check
            return None
        if tax_rate is None or tax_rate != tax_rate:
            tax_rate = 0.21  # fallback to a typical statutory rate when unavailable

        total_debt = info.get("totalDebt") or 0
        total_cash = info.get("totalCash") or 0
        book_value = info.get("bookValue")
        shares = info.get("sharesOutstanding")
        if book_value is None or not shares:
            return None
        total_equity = book_value * shares

        invested_capital = total_debt + total_equity - total_cash
        if invested_capital <= 0:
            return None

        nopat = float(ebit) * (1 - float(tax_rate))
        return round(nopat / invested_capital * 100, 2)
    except Exception:
        return None


def _normalize_dividend_yield_pct(info):
    """
    yfinance's dividendYield field is already percentage-scaled (0.33 means
    0.33%), including for ETFs/instruments with no dividendRate. Guessing
    the scale from magnitude alone is unsafe -- small legitimate yields
    (e.g. SPY at 0.98%) are indistinguishable from an already-scaled value
    that still needs *100. Prefer cross-checking against dividendRate/price
    when available (unambiguous), otherwise trust dividendYield as-is.
    """
    dy = info.get("dividendYield")
    if dy is None:
        return None

    rate = info.get("dividendRate")
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if rate and price:
        return round(rate / price * 100, 2)

    return round(dy, 2)


def score_quality(info, tk):
    breakdown, total = {}, 0
    roe = info.get("returnOnEquity")
    if roe is not None:
        roe_pct = round(roe * 100, 2) if abs(roe) < 10 else round(roe, 2)
        roic_pct = _get_roic(tk, info) if roe_pct > 50 else None
        if roic_pct is not None and (roe_pct - roic_pct) > 20:
            # ROE looks inflated relative to ROIC -- score on ROIC instead and
            # flag it so the frontend can warn instead of showing a misleading 30/30.
            s = min(30, max(0, int(roic_pct * 1.5))) if roic_pct > 0 else 0
            breakdown["roe"] = {
                "value": roe_pct,
                "score": s,
                "flag": f"ROE {roe_pct}% likely inflated by buybacks (ROIC {roic_pct}%); scored on ROIC instead",
            }
        else:
            s = min(30, max(0, int(roe_pct * 1.5))) if roe_pct > 0 else 0
            breakdown["roe"] = {"value": roe_pct, "score": s}
        total += s
    else: breakdown["roe"] = {"value": "N/A", "score": 0}

    margin = info.get("profitMargins")
    if margin is not None:
        margin_pct = round(margin * 100, 2) if abs(margin) < 10 else round(margin, 2)
        s = min(25, max(0, int(margin_pct * 1.0))) if margin_pct > 0 else 0
        breakdown["profit_margin"] = {"value": margin_pct, "score": s}; total += s
    else: breakdown["profit_margin"] = {"value": "N/A", "score": 0}

    de = info.get("debtToEquity")
    if de is not None:
        de_val = round(de, 2)
        if de_val < 50: s = 25
        elif de_val < 100: s = 20
        elif de_val < 200: s = 10
        else: s = 0
        breakdown["debt_to_equity"] = {"value": de_val, "score": s}; total += s
    else: breakdown["debt_to_equity"] = {"value": "N/A", "score": 15}; total += 15

    rg = info.get("revenueGrowth")
    if rg is not None:
        rg_pct = round(rg * 100, 2) if abs(rg) < 10 else round(rg, 2)
        s = min(20, max(0, int(rg_pct * 1.0))) if rg_pct > 0 else 0
        breakdown["revenue_growth"] = {"value": rg_pct, "score": s}; total += s
    else: breakdown["revenue_growth"] = {"value": "N/A", "score": 0}

    return {"score": min(total, 100), "breakdown": breakdown}

def score_valuation(info):
    breakdown, total = {}, 0
    pe = info.get("trailingPE") or info.get("forwardPE")
    if pe is not None:
        pe = round(pe, 2)
        if pe < 0: s = 0
        elif pe < 10: s = 40
        elif pe < 15: s = 35
        elif pe < 20: s = 25
        elif pe < 30: s = 15
        elif pe < 50: s = 5
        else: s = 0
        breakdown["pe_ratio"] = {"value": pe, "score": s}; total += s
    else: breakdown["pe_ratio"] = {"value": "N/A", "score": 0}

    pb = info.get("priceToBook")
    if pb is not None:
        pb = round(pb, 2)
        if pb < 1: s = 30
        elif pb < 2: s = 25
        elif pb < 3: s = 20
        elif pb < 5: s = 10
        else: s = 0
        breakdown["pb_ratio"] = {"value": pb, "score": s}; total += s
    else: breakdown["pb_ratio"] = {"value": "N/A", "score": 0}

    dy_pct = _normalize_dividend_yield_pct(info)
    if dy_pct is not None:
        s = min(30, max(0, int(dy_pct * 8)))
        breakdown["dividend_yield"] = {"value": dy_pct, "score": s}; total += s
    else: breakdown["dividend_yield"] = {"value": "N/A", "score": 0}

    return {"score": min(total, 100), "breakdown": breakdown}

# ==========================================
# 主 API 端點 (已整合併行處理 DCF 與 AI)
# ==========================================
@app.get("/analyze")
async def analyze(symbol: str = Query(...), market: str = Query("US"), ai_report: bool = Query(False)):
    # Local code plus the market dropdown: 0388 + HK, 388 + HK, 2330 + TW.
    ticker_symbol = normalize_symbol(symbol, market)

    try:
        # 已復原為最乾淨的 Ticker
        tk = yf.Ticker(ticker_symbol)
        
        # 抓取圖表數據
        hist = tk.history(period="1y")
        
        # 過濾掉 Yahoo Finance 傳回來的空值 (NaN) 行，防止 JSON 崩潰
        hist = hist.dropna(subset=['Close'])
        
        if hist.empty:
            return {"error": f"Cannot find any data for {ticker_symbol}"}
            
        chart_dates = [d.strftime('%Y-%m-%d') for d in hist.index]
        chart_prices = [round(p, 2) for p in hist['Close']]
        real_price = chart_prices[-1]

        currency_map = {"HK": "HKD", "TW": "TWD", "US": "USD", "CRYPTO": "USD"}

        # 抓取基本面數據
        try:
            info = tk.info
            quality = score_quality(info, tk)
            valuation = score_valuation(info)
            overall = round(quality["score"] * 0.55 + valuation["score"] * 0.45)
            name = info.get("shortName") or info.get("longName") or ticker_symbol
            sector = info.get("sector") or "N/A"
            # Quote currency comes from the security, not the market dropdown.
            # 0388.HK is HKD even if the dropdown says US.
            display_currency = info.get("currency") or currency_map.get(market, "USD")
        except Exception:
            display_currency = currency_map.get(market, "USD")
            quality = {"score": "-", "breakdown": {"roe": {"value": "Rate Limited", "score": 0}}}
            valuation = {"score": "-", "breakdown": {"pe_ratio": {"value": "Rate Limited", "score": 0}}}
            overall = "-"
            name = f"{ticker_symbol} (Live Chart, API Limited)"
            sector = "N/A"

        # 抓取新聞 -- 獨立 try/except，Yahoo 新聞端點不穩定時不應拖垮整個分析結果
        news_list = []
        news_summary = "暫無新聞"
        try:
            raw_news = tk.news
            if raw_news:
                for n in raw_news:
                    title = n.get("content", {}).get("title", "") or n.get("title", "")
                    link_obj = n.get("content", {}).get("clickThroughUrl", {}) or n.get("link", "")
                    link = link_obj.get("url", "") if isinstance(link_obj, dict) else link_obj
                    publisher = n.get("content", {}).get("provider", {}).get("displayName", "") or n.get("publisher", "")
                    if title and link: news_list.append({"title": title, "link": link, "publisher": publisher})
                    if len(news_list) >= 3: break
                if news_list:
                    news_summary = " | ".join([n["title"] for n in news_list])
        except Exception:
            pass  # Yahoo news endpoint flaky (e.g. "Will be right back") -- keep going without news

        # 準備基礎返回結果
        result = {
            "symbol": ticker_symbol,
            "name": name,
            "sector": sector,
            "price": real_price,
            "currency": display_currency,
            "quality": quality,
            "valuation": valuation,
            "overall_score": overall,
            "chart_data": {"dates": chart_dates, "prices": chart_prices},
            "news": news_list
        }
        
        # ==========================================
        # 同步啟動 DCF 計算與 AI 分析 (背景並行處理不卡畫面)
        # ==========================================
        dcf_task = asyncio.to_thread(dcf_engine.calculate, symbol, market)
        ai_task = None

        if ai_report: 
            ticker_data = {
                "symbol": ticker_symbol,
                "roe": quality.get("breakdown", {}).get("roe", {}).get("value", "N/A"),
                "pe": valuation.get("breakdown", {}).get("pe_ratio", {}).get("value", "N/A"),
                "debt_to_equity": quality.get("breakdown", {}).get("debt_to_equity", {}).get("value", "N/A")
            }
            ai_task = analyst.generate_report(ticker_data, news_summary)

        # 等待 DCF 任務完成
        try:
            result["dcf_valuation"] = await dcf_task
        except Exception as e:
            result["dcf_valuation"] = {"error": f"DCF 失敗: {str(e)}"}

        # 等待 AI 任務完成 (如果有觸發)
        if ai_task:
            raw_ai_response = await ai_task
            try:
                result["ai_report"] = json.loads(raw_ai_response)
            except json.JSONDecodeError:
                result["ai_report"] = {"error": "AI 返回格式解析失敗", "raw_output": raw_ai_response}

        return result

    except Exception as e:
        err_msg = str(e)
        # yfinance 在 Yahoo 端點被限流/回維護頁時會拋出這個固定字串，
        # 其實不是 Yahoo 全站掛掉，而是這次請求被擋。用友善訊息取代，
        # 避免用戶誤判成系統性故障。
        if "YAHOO! FINANCE IS CURRENTLY DOWN" in err_msg or "Will be right back" in err_msg:
            return {"error": f"Yahoo Finance 暫時限流中，請稍等幾秒再試一次 ({ticker_symbol})"}
        return {"error": f"API 發生錯誤: {err_msg}"}


# ==========================================
# Dimension 8: Technical Trend Screening (Minervini Trend Template)
# Educational screening tool -- scores objective rule counts, not buy/sell calls.
# ==========================================
class ScreenRequest(BaseModel):
    symbols: list[str]
    market: str = "US"


def _resolve_symbol(symbol: str, market: str) -> str:
    return normalize_symbol(symbol, market)


@app.get("/trend-score")
async def trend_score(symbol: str = Query(...), market: str = Query("US")):
    ticker_symbol = _resolve_symbol(symbol, market)
    return await asyncio.to_thread(get_trend_score, ticker_symbol, market)


@app.post("/screen")
async def screen(req: ScreenRequest):
    async def score_one(sym: str):
        ticker_symbol = _resolve_symbol(sym, req.market)
        try:
            return await asyncio.to_thread(get_trend_score, ticker_symbol, req.market)
        except Exception as e:
            return {"symbol": ticker_symbol, "error": f"Screening failed: {str(e)}"}

    results = await asyncio.gather(*(score_one(s) for s in req.symbols))

    # Sort by trend_score descending; symbols with errors sink to the bottom.
    def sort_key(r):
        return r.get("trend_score", -1) if "error" not in r else -1

    results = sorted(results, key=sort_key, reverse=True)
    return {"results": results}