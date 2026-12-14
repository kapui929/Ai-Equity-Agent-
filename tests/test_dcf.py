"""Unit tests for symbol normalisation, currency conversion, and DCF math."""

import unittest

from app.services.dcf_model import (
    _choose_base_fcf,
    assumption_params,
    choose_terminal_growth,
    convert_to_quote,
    cost_of_equity,
    project_equity_value,
    select_cash_bridge,
    sensitivity_table,
    to_fcff,
    weighted_average_cost,
)
from app.services.symbols import normalize_symbol


class SymbolNormalisationTests(unittest.TestCase):
    def test_hk_primary_code_is_zero_padded(self):
        self.assertEqual(normalize_symbol("0388", "HK"), "0388.HK")
        self.assertEqual(normalize_symbol("388", "HK"), "0388.HK")
        self.assertEqual(normalize_symbol("0700", "HK"), "0700.HK")
        self.assertEqual(normalize_symbol("9988", "hk"), "9988.HK")

    def test_explicit_suffix_is_not_appended_twice(self):
        self.assertEqual(normalize_symbol("0388.HK", "HK"), "0388.HK")
        self.assertEqual(normalize_symbol("388.hk", "HK"), "0388.HK")
        self.assertEqual(normalize_symbol("2330.TW", "TW"), "2330.TW")

    def test_explicit_suffix_wins_over_the_dropdown(self):
        # Choosing US and typing 0388.HK must still be the Hong Kong listing.
        self.assertEqual(normalize_symbol("0388.HK", "US"), "0388.HK")

    def test_other_markets(self):
        self.assertEqual(normalize_symbol("aapl", "US"), "AAPL")
        self.assertEqual(normalize_symbol("2330", "TW"), "2330.TW")
        self.assertEqual(normalize_symbol("BTC", "CRYPTO"), "BTC-USD")
        self.assertEqual(normalize_symbol("BTC-USD", "CRYPTO"), "BTC-USD")


class CurrencyConversionTests(unittest.TestCase):
    def test_cny_amount_scales_into_hkd(self):
        self.assertAlmostEqual(convert_to_quote(243, "CNY", "HKD", 1.17), 243 * 1.17)

    def test_same_currency_ignores_a_missing_rate(self):
        self.assertEqual(convert_to_quote(100, "HKD", "HKD", None), 100)
        self.assertEqual(convert_to_quote(100, "TWD", "TWD", 1.5), 100)

    def test_missing_rate_does_not_silently_mix_currencies(self):
        with self.assertRaises(ValueError):
            convert_to_quote(100, "CNY", "HKD", None)


class CashBridgeTests(unittest.TestCase):
    def test_exchange_uses_cash_flow_cash_not_client_balances(self):
        # HKEX 31 Dec 2025: balance-sheet cash 182.7bn includes margin and
        # clearing funds; cash-flow cash of 19.353bn is corporate cash.
        bridge = select_cash_bridge(
            bs_cash=182_724_000_000,
            bs_short_term_investments=135_532_000_000,
            cfs_end_cash=19_353_000_000,
            total_debt=851_000_000,
            info_total_cash=291_596_992_512,
            is_financial=True,
        )
        self.assertEqual(bridge["treatment"], "corporate_cash_ex_client_funds")
        self.assertEqual(bridge["cash"], 19_353_000_000)
        self.assertEqual(bridge["debt"], 851_000_000)
        self.assertNotEqual(bridge["cash"], 291_596_992_512)

    def test_operating_company_uses_cash_plus_short_term_investments(self):
        bridge = select_cash_bridge(
            bs_cash=36_305_000_000,
            bs_short_term_investments=20_417_000_000,
            cfs_end_cash=36_305_000_000,
            total_debt=80_111_000_000,
            info_total_cash=56_722_000_000,
            is_financial=False,
        )
        self.assertEqual(bridge["treatment"], "cash_and_sti")
        self.assertEqual(bridge["cash"], 56_722_000_000)
        self.assertEqual(bridge["debt"], 80_111_000_000)
        self.assertEqual(bridge["net_cash"], 56_722_000_000 - 80_111_000_000)

    def test_bank_without_a_corporate_split_has_no_cash_bridge(self):
        bridge = select_cash_bridge(
            bs_cash=100,
            bs_short_term_investments=0,
            cfs_end_cash=100,
            total_debt=5_000,
            info_total_cash=100,
            is_financial=True,
        )
        self.assertEqual(bridge["treatment"], "financial_no_bridge")
        self.assertEqual(bridge["net_cash"], 0)


class DcfMathTests(unittest.TestCase):
    def test_terminal_growth_does_not_exceed_the_risk_free_rate(self):
        hk, _ = choose_terminal_growth(0.040, 0.028, 0.09)
        tw, _ = choose_terminal_growth(0.030, 0.015, 0.09)
        us, _ = choose_terminal_growth(0.035, 0.043, 0.10)
        self.assertAlmostEqual(hk, 0.028)
        self.assertAlmostEqual(tw, 0.015)
        self.assertAlmostEqual(us, 0.035)
        self.assertLessEqual(hk, 0.028)
        self.assertLessEqual(tw, 0.015)
        self.assertLess(tw, 0.02)  # the old 2% floor no longer applies

    def test_terminal_growth_stays_under_the_discount_rate(self):
        tg, _ = choose_terminal_growth(0.040, 0.050, 0.040)
        self.assertLessEqual(tg, 0.040 - 0.015)

    def test_low_beta_is_not_floored_and_wacc_is_not_clamped(self):
        ke, beta, _ = cost_of_equity(0.028, 0.431, 0.065)
        self.assertAlmostEqual(beta, 0.431)
        self.assertAlmostEqual(ke, 0.028 + 0.431 * 0.065)
        wacc, _, _ = weighted_average_cost(0.04, 0.03, 0, 100, 0.21)
        self.assertAlmostEqual(wacc, 0.04)
        self.assertLess(wacc, 0.06)

    def test_fcff_adds_back_after_tax_interest_only_for_operating_companies(self):
        self.assertAlmostEqual(to_fcff(100, 10, 0.20, financial=False), 108)
        self.assertAlmostEqual(to_fcff(100, 10, 0.20, financial=True), 100)

    def test_zero_growth_gordon_value(self):
        # Perpetuity of 100 at 10% is worth 1,000. A 10-year explicit forecast
        # at 0% growth plus a zero-growth terminal value must land on that.
        result = project_equity_value(100, 0.0, 0.0, 0.10, 0, 0, 1)
        annuity = (1 - 1.1 ** -10) / 0.1
        expected = 100 * annuity + 1000 / (1.1 ** 10)
        self.assertAlmostEqual(result["equity_value"], expected, places=6)
        self.assertAlmostEqual(result["target_price"], 1000, places=6)

        with_cash = project_equity_value(100, 0.0, 0.0, 0.10, 50, 20, 2)
        self.assertAlmostEqual(with_cash["target_price"], (expected + 30) / 2, places=6)

    def test_sensitivity_recomputes_the_whole_forecast(self):
        fcf, growth, tg, rate = 100.0, 0.10, 0.02, 0.08
        cash, debt, shares = 50.0, 20.0, 10.0
        base = project_equity_value(fcf, growth, tg, rate, cash, debt, shares)
        table = sensitivity_table(fcf, growth, tg, rate, cash, debt, shares)

        self.assertEqual(table["rows"][2]["values"][2], round(base["target_price"], 2))

        higher_rate = project_equity_value(fcf, growth, tg, rate + 0.02, cash, debt, shares)
        self.assertEqual(table["rows"][4]["values"][2], round(higher_rate["target_price"], 2))

        higher_growth = project_equity_value(fcf, growth, tg + 0.01, rate, cash, debt, shares)
        self.assertEqual(table["rows"][2]["values"][4], round(higher_growth["target_price"], 2))

        # The previous table reused the base-case explicit forecast and only
        # replaced the terminal value. That number must not match a cell
        # whose terminal growth also changes years 6-10.
        last_fcf = base["projections"][-1]["fcf"]
        g2 = tg + 0.01
        tv_only = last_fcf * (1 + g2) / (rate - g2)
        pv_terminal = tv_only / ((1 + rate) ** 10)
        old_price = round((base["pv_explicit"] + pv_terminal + cash - debt) / shares, 2)
        self.assertNotEqual(table["rows"][2]["values"][4], old_price)

    def test_undefined_terminal_value_is_rejected(self):
        self.assertIsNone(project_equity_value(100, 0.05, 0.10, 0.08, 0, 0, 1))

    def test_negative_latest_year_stays_in_the_median(self):
        history = [
            {"year": "2023", "fcf": 100},
            {"year": "2024", "fcf": 80},
            {"year": "2025", "fcf": 60},
            {"year": "2026", "fcf": -40},
        ]
        _, base, note, _ = _choose_base_fcf(history, {}, "HKD", "HKD", 1)
        # Median of -40, 60, 80, 100. Dropping the negative year would give 80.
        self.assertAlmostEqual(base, 70)
        self.assertIn("not positive", note)

    def test_quote_currency_picks_the_discount_rate_market(self):
        self.assertEqual(assumption_params("US", "HKD")["rf"], 0.028)
        self.assertEqual(assumption_params("HK", "HKD")["rf"], 0.028)
        self.assertEqual(assumption_params("CRYPTO", "USD")["erp"], 0.150)


if __name__ == "__main__":
    unittest.main()
