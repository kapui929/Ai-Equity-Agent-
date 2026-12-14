"""Relative strength must mean 'outperformed', including in a down market."""

import unittest

from app.services.trend_score import calculate_relative_strength


class RelativeStrengthTests(unittest.TestCase):
    def test_down_market_does_not_reward_the_bigger_loser(self):
        # HKEX-like: stock -9.4%, benchmark -11.6%. The stock fell less.
        outperformed = calculate_relative_strength(-0.09445, -0.11622)
        # Tencent-like: stock -41.8%, benchmark -11.6%. The stock fell more.
        underperformed = calculate_relative_strength(-0.41755, -0.11622)

        self.assertGreater(outperformed, 1)
        self.assertLess(underperformed, 1)
        # The old return/return ratio did the opposite: -0.094/-0.116 < 1
        # and -0.418/-0.116 > 1.
        self.assertLess(-0.09445 / -0.11622, 1)
        self.assertGreater(-0.41755 / -0.11622, 1)

    def test_up_market_still_flags_outperformance(self):
        self.assertGreater(calculate_relative_strength(0.20, 0.10), 1)
        self.assertLess(calculate_relative_strength(0.05, 0.10), 1)

    def test_missing_or_wiped_out_returns_are_not_scored(self):
        self.assertIsNone(calculate_relative_strength(None, 0.1))
        self.assertIsNone(calculate_relative_strength(0.1, None))
        self.assertIsNone(calculate_relative_strength(-0.2, -1.0))


if __name__ == "__main__":
    unittest.main()
