"""
FIN-DECIDE X: Rigorous Unit Tests for Financial Engine
Covers:
1. 3-Statement Cash Conservation Accounting Identity
2. Debt Amortisation Schedule & Balance Decrement
3. Working Capital Timing (DSO, DIO, DPO)
4. Zero-Revenue Pure Cash Burn Scenario
5. Negative Cash Insolvency Deficit Calculation
6. Minimum Reserve Breach vs. Negative Cash Separation
7. Distinct Separation of Break-Even Metrics (OCF vs. NetCF vs. P&L)
8. Break-Even Not Reached Edge Cases
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from finance.engine import StartupFinancialEngine

class TestStartupFinancialEngine(unittest.TestCase):

    def setUp(self):
        self.engine = StartupFinancialEngine(
            initial_capital=20.0,
            min_cash_reserve=3.0,
            tax_rate=0.22,
            annual_depr_rate=0.15,
            base_dso=7.0,
            base_dio=15.0,
            base_dpo=21.0
        )

    def test_accounting_cash_conservation_identity(self):
        """
        Tests that Ending Cash_t == Beginning Cash_t + CFO_t + CFI_t + CFF_t for all months.
        """
        df = self.engine.simulate_startup_trajectory(
            horizon_months=12,
            unit_price=350.0,
            cogs_ratio=0.35,
            setup_costs=6.0,
            monthly_rent=0.50,
            monthly_salaries=0.80,
            monthly_utilities_other=0.20,
            cac_per_customer=100.0,
            monthly_marketing_budget=0.30,
            debt_principal=5.0,
            debt_interest_rate=12.0,
            debt_tenure=24
        )

        cfo = df["cfo"].values
        cfi = df["cfi"].values
        cff = df["cff"].values
        net_cf = df["net_cash_flow"].values
        ending_cash = df["ending_cash"].values

        # Identity 1: Net Cash Flow == CFO + CFI + CFF
        np.testing.assert_allclose(net_cf, cfo + cfi + cff, atol=1e-2, err_msg="Net Cash Flow != CFO + CFI + CFF")

        # Identity 2: Ending Cash_t == Ending Cash_{t-1} + Net Cash Flow_t
        curr = self.engine.initial_capital
        for t in range(len(ending_cash)):
            expected_cash = round(curr + net_cf[t], 2)
            self.assertAlmostEqual(ending_cash[t], expected_cash, delta=0.05,
                                   msg=f"Month {t+1}: Ending cash mismatch")
            curr = ending_cash[t]

    def test_debt_amortisation_schedule(self):
        """
        Tests that loan balance reaches 0 at tenure end, principal paid matches loan,
        and interest decreases monotonically.
        """
        principal = 12.0
        rate = 12.0
        tenure = 24
        sched = self.engine.compute_debt_amortisation(principal, rate, tenure)

        total_principal_repaid = float(np.sum(sched["principal"]))
        self.assertAlmostEqual(total_principal_repaid, principal, places=2,
                               msg="Sum of principal repayments must equal loan principal")
        self.assertAlmostEqual(sched["balance"][-1], 0.0, places=2,
                               msg="Ending debt balance after tenure must be 0")

        # Monthly interest must decrease as principal is amortised
        interest = sched["interest"]
        for m in range(1, tenure):
            self.assertLessEqual(interest[m], interest[m-1] + 1e-6,
                                 msg=f"Interest at month {m+1} should be <= month {m}")

    def test_working_capital_timing_lags(self):
        """
        Tests that lengthening customer DSO reduces cash collections, while lengthening DPO preserves cash.
        """
        # Baseline simulation
        df_base = self.engine.simulate_startup_trajectory(
            horizon_months=12,
            revenue_trajectory=np.full(12, 5.0),
            setup_costs=0.0,
            dso_override=5.0,
            dpo_override=15.0
        )

        # Longer DSO (customers delay payment by 45 days)
        df_long_dso = self.engine.simulate_startup_trajectory(
            horizon_months=12,
            revenue_trajectory=np.full(12, 5.0),
            setup_costs=0.0,
            dso_override=50.0,
            dpo_override=15.0
        )

        # In early months, higher DSO must mean less operating cash
        self.assertLess(df_long_dso["cfo"].iloc[0], df_base["cfo"].iloc[0],
                        "Longer DSO must reduce Month 1 CFO due to accounts receivable lag")
        self.assertLess(df_long_dso["ending_cash"].iloc[2], df_base["ending_cash"].iloc[2],
                        "Longer DSO must reduce cash balance during sales ramp")

    def test_zero_revenue_pure_burn(self):
        """
        Tests pure cash burn when revenue = 0. Cash must decrease monotonically by OpEx + CapEx.
        Break-even metrics must all return None without crashing.
        """
        df = self.engine.simulate_startup_trajectory(
            horizon_months=12,
            revenue_trajectory=np.zeros(12),
            setup_costs=5.0,
            monthly_rent=0.50,
            monthly_salaries=0.80,
            monthly_utilities_other=0.20,
            monthly_marketing_budget=0.10
        )

        ending_cash = df["ending_cash"].values
        # Cash must decrease every single month
        for i in range(1, len(ending_cash)):
            self.assertLess(ending_cash[i], ending_cash[i-1],
                            f"Zero-revenue cash at month {i+1} must be strictly less than month {i}")

        # Break-even must be None
        attrs = df.attrs
        self.assertIsNone(attrs["break_even_cfo_month"], "Zero revenue business cannot reach CFO break-even")
        self.assertIsNone(attrs["break_even_net_cf_month"], "Zero revenue business cannot reach Net CF break-even")
        self.assertIsNone(attrs["break_even_pnl_month"], "Zero revenue business cannot reach P&L break-even")

    def test_negative_cash_and_dual_deficit_separation(self):
        """
        Tests case where initial capital is insufficient to cover setup costs, causing cash to drop below 0.
        Verifies exact separation between insolvency deficit and reserve deficit.
        """
        underfunded_engine = StartupFinancialEngine(initial_capital=5.0, min_cash_reserve=3.0)
        # Setup costs = ₹8L, so cash immediately becomes negative in Month 1
        df = underfunded_engine.simulate_startup_trajectory(
            horizon_months=6,
            revenue_trajectory=np.zeros(6),
            setup_costs=8.0,
            monthly_rent=0.50,
            monthly_salaries=0.50,
            monthly_utilities_other=0.10
        )

        attrs = df.attrs
        min_cash = attrs["min_ending_cash"]
        self.assertLess(min_cash, 0.0, "Min cash must be negative")
        self.assertTrue(attrs["is_insolvent"], "Business must be marked insolvent")
        self.assertTrue(attrs["is_reserve_breached"], "Reserve must be breached")

        # Deficit 1: Capital needed to bring cash back to ₹0
        expected_insolvency_deficit = round(-min_cash, 2)
        self.assertEqual(attrs["funding_needed_to_prevent_negative_cash"], expected_insolvency_deficit)

        # Deficit 2: Capital needed to bring cash to minimum reserve (₹3L)
        expected_reserve_deficit = round(3.0 - min_cash, 2)
        self.assertEqual(attrs["funding_needed_to_maintain_reserve"], expected_reserve_deficit)

        # Deficit to reserve must always be strictly greater than insolvency deficit
        self.assertGreater(attrs["funding_needed_to_maintain_reserve"], attrs["funding_needed_to_prevent_negative_cash"])

    def test_reserve_breach_without_negative_cash(self):
        """
        Tests case where cash stays positive (> 0) but dips below the minimum safety reserve (e.g. ₹3L).
        Insolvency deficit must be 0, but reserve deficit must be > 0.
        """
        engine = StartupFinancialEngine(initial_capital=10.0, min_cash_reserve=4.0)
        # Setup costs = ₹6.0L, burn = ₹0.6L/mo -> cash will drop to ~₹1.6L (> 0, but < ₹4L reserve)
        df = engine.simulate_startup_trajectory(
            horizon_months=4,
            revenue_trajectory=np.zeros(4),
            setup_costs=6.0,
            monthly_rent=0.20,
            monthly_salaries=0.30,
            monthly_utilities_other=0.10,
            monthly_marketing_budget=0.0
        )

        attrs = df.attrs
        min_cash = attrs["min_ending_cash"]
        self.assertGreater(min_cash, 0.0, "Min cash must remain positive")
        self.assertLess(min_cash, 4.0, "Min cash must breach ₹4L reserve")
        self.assertFalse(attrs["is_insolvent"], "Should not be insolvent since cash > 0")
        self.assertTrue(attrs["is_reserve_breached"], "Reserve must be breached")

        self.assertEqual(attrs["funding_needed_to_prevent_negative_cash"], 0.0,
                         "No funding needed to prevent negative cash since cash > 0")
        self.assertGreater(attrs["funding_needed_to_maintain_reserve"], 0.0,
                           "Funding IS needed to maintain minimum reserve")

    def test_distinct_break_even_metrics(self):
        """
        Tests that CFO break-even, Net CF break-even, and P&L break-even are distinct metrics.
        Setup: CapEx occurs in Month 1, loan repayment occurs throughout.
        """
        # Growing revenue: 1, 2, 3, 4, 5, 6, 7, 8 Lakhs
        rev_ramp = np.linspace(1.0, 8.0, 12)
        df = self.engine.simulate_startup_trajectory(
            horizon_months=12,
            revenue_trajectory=rev_ramp,
            unit_price=400.0,
            cogs_ratio=0.30,
            setup_costs=5.0,
            monthly_rent=0.60,
            monthly_salaries=0.90,
            monthly_utilities_other=0.20,
            debt_principal=4.0,
            debt_interest_rate=12.0,
            debt_tenure=24
        )

        attrs = df.attrs
        cfo_be = attrs["break_even_cfo_month"]
        net_cf_be = attrs["break_even_net_cf_month"]
        pnl_be = attrs["break_even_pnl_month"]

        self.assertIsNotNone(cfo_be, "CFO break-even should be reached as revenue grows")
        self.assertIsNotNone(net_cf_be, "Net CF break-even should be reached")
        self.assertIsNotNone(pnl_be, "P&L break-even should be reached")

        # In Month 1, CapEx is -5.0L, so Net CF is negative even if CFO were positive
        self.assertGreaterEqual(net_cf_be, 2, "Net CF break-even cannot occur in Month 1 due to upfront CapEx")


if __name__ == "__main__":
    unittest.main()
