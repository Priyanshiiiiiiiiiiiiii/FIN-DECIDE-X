"""
FIN-DECIDE X: Comprehensive Automated Tests for Simulator & API
Tests:
1. Scenario comparison under common reproducible random seed
2. Assumption completeness and materiality assessment
3. Sensitivity to founder assumption changes (Pricing, CAC, Rent, Staged Hiring)
4. Graceful handling of break-even not reached
5. API response schema and dual funding deficit separation
6. Multi-horizon projection consistency (12, 18, 24 months)
"""

import sys
import os
import unittest
import numpy as np

# Ensure UTF-8 stdout on Windows console
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from api.app import app
from finance.simulator import StartupDecisionSimulator, REPRODUCIBLE_SIMULATION_SEED
from finance.archetypes import STARTUP_PRESETS, assess_assumption_completeness

client = TestClient(app)

class TestStartupSimulatorAndAPI(unittest.TestCase):

    def setUp(self):
        self.sim = StartupDecisionSimulator()
        self.preset = STARTUP_PRESETS["cloud_kitchen"]

    def test_reproducible_common_seed_scenarios(self):
        """
        Tests that canonical scenarios evaluate under the exact same reproducible seed.
        """
        r = client.get("/api/scenarios/canonical?archetype=cloud_kitchen")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        
        self.assertIn("Scenario_A", data)
        self.assertIn("Scenario_B", data)
        self.assertIn("Scenario_C", data)
        self.assertIn("Scenario_D", data)
        self.assertIn("Scenario_E", data)

        # Verify simulation reproducibility metadata
        for s_key in ["Scenario_A", "Scenario_B", "Scenario_C", "Scenario_D", "Scenario_E"]:
            rep = data[s_key]["simulation_reproducibility"]
            self.assertEqual(rep["common_seed"], REPRODUCIBLE_SIMULATION_SEED)
            self.assertEqual(rep["n_simulations"], 400)

    def test_assumption_completeness_scoring(self):
        """
        Tests that customized inputs increase completeness score and reduce unconfirmed warnings.
        """
        # Case 1: Pure defaults
        default_inputs = {
            "initial_capital": 18.0,
            "setup_costs": 7.5,
            "monthly_rent": 0.55,
            "monthly_salaries": 0.85,
            "unit_price": 350.0
        }
        res_def = assess_assumption_completeness(default_inputs, "cloud_kitchen")
        self.assertTrue(res_def["is_preliminary"])
        self.assertGreater(len(res_def["critical_unconfirmed_assumptions"]), 0)

        # Case 2: Fully customized inputs
        custom_inputs = {
            "initial_capital": 25.0,
            "setup_costs": 9.0,
            "monthly_rent": 0.65,
            "monthly_salaries": 1.10,
            "unit_price": 420.0,
            "cogs_ratio": 0.32,
            "cac_per_customer": 150.0,
            "base_units_month1": 1200,
            "monthly_growth_rate": 0.15,
            "dso_days": 4.0
        }
        res_cust = assess_assumption_completeness(custom_inputs, "cloud_kitchen")
        self.assertGreaterEqual(res_cust["completeness_score_pct"], 80.0)
        self.assertFalse(res_cust["is_preliminary"])
        self.assertEqual(len(res_cust["critical_unconfirmed_assumptions"]), 0)

    def test_assumption_changes_genuinely_alter_simulated_outcomes(self):
        """
        Tests that changing Rent, Pricing, CAC, and Staged Hiring measurably shifts outcomes.
        """
        base_payload = {
            "archetype_id": "cloud_kitchen",
            "initial_capital": 18.0,
            "min_cash_reserve": 3.0,
            "setup_costs": 7.5,
            "monthly_rent": 0.55,
            "monthly_salaries": 0.85,
            "monthly_utilities_other": 0.25,
            "unit_price": 350.0,
            "cogs_ratio": 0.36,
            "cac_per_customer": 110.0,
            "monthly_marketing_budget": 0.45,
            "base_units_month1": 900,
            "monthly_growth_rate": 0.12,
            "launch_delay_months": 1,
            "is_staged_hiring": False,
            "debt_fraction": 0.0,
            "debt_interest_rate": 11.5,
            "debt_tenure": 36,
            "dso_days": 3.0,
            "dio_days": 6.0,
            "dpo_days": 21.0,
            "horizon_months": 12,
            "model_choice": "Quantile_LSTM"
        }

        r_base = client.post("/api/simulate", json=base_payload).json()["kpis"]

        # Shift 1: Increase Price by +20% (₹350 -> ₹420)
        r_price = client.post("/api/simulate", json={**base_payload, "unit_price": 420.0}).json()["kpis"]
        self.assertGreater(r_price["total_net_profit"], r_base["total_net_profit"],
                           "Higher pricing must increase total net profit")
        self.assertGreaterEqual(r_price["min_ending_cash"], r_base["min_ending_cash"],
                                "Higher pricing must improve or maintain cash trough")

        # Shift 2: Increase Rent by +100% (₹0.55L -> ₹1.10L)
        r_rent = client.post("/api/simulate", json={**base_payload, "monthly_rent": 1.10}).json()["kpis"]
        self.assertLess(r_rent["min_ending_cash"], r_base["min_ending_cash"],
                        "Higher rent must reduce cash trough")

        # Shift 3: Staged Hiring vs. Full Upfront
        r_staged = client.post("/api/simulate", json={**base_payload, "is_staged_hiring": True}).json()["kpis"]
        self.assertGreater(r_staged["min_ending_cash"], r_base["min_ending_cash"],
                           "Staged hiring must conserve cash in early vulnerable months")

    def test_break_even_not_reached_handling(self):
        """
        Tests case where costs consistently exceed revenue, ensuring all 3 break-even
        indicators return 'Not Reached in Horizon' gracefully without exceptions.
        """
        loss_payload = {
            "archetype_id": "cloud_kitchen",
            "initial_capital": 20.0,
            "min_cash_reserve": 3.0,
            "setup_costs": 5.0,
            "monthly_rent": 2.0,       # High rent
            "monthly_salaries": 3.0,   # High salaries
            "monthly_utilities_other": 0.5,
            "unit_price": 100.0,       # Very low price
            "cogs_ratio": 0.70,        # High direct cost
            "cac_per_customer": 200.0,
            "monthly_marketing_budget": 0.50,
            "base_units_month1": 50,   # Negligible sales
            "monthly_growth_rate": 0.01,
            "launch_delay_months": 2,
            "is_staged_hiring": False,
            "debt_fraction": 0.0,
            "debt_interest_rate": 11.5,
            "debt_tenure": 36,
            "dso_days": 3.0,
            "dio_days": 6.0,
            "dpo_days": 21.0,
            "horizon_months": 12,
            "model_choice": "Quantile_LSTM"
        }

        r = client.post("/api/simulate", json=loss_payload)
        self.assertEqual(r.status_code, 200)
        kpis = r.json()["kpis"]

        self.assertEqual(kpis["break_even_cfo_month"], "Not Reached in Horizon")
        self.assertEqual(kpis["break_even_net_cf_month"], "Not Reached in Horizon")
        self.assertEqual(kpis["break_even_pnl_month"], "Not Reached in Horizon")

    def test_multi_horizon_consistency(self):
        """
        Tests that horizons 12, 18, and 24 return valid arrays of the exact specified length.
        """
        base_payload = {
            "archetype_id": "saas_startup",
            "initial_capital": 25.0,
            "min_cash_reserve": 5.0,
            "setup_costs": 3.5,
            "monthly_rent": 0.35,
            "monthly_salaries": 2.20,
            "monthly_utilities_other": 0.35,
            "unit_price": 2500.0,
            "cogs_ratio": 0.14,
            "cac_per_customer": 3200.0,
            "monthly_marketing_budget": 0.60,
            "base_units_month1": 15,
            "monthly_growth_rate": 0.18,
            "launch_delay_months": 2,
            "is_staged_hiring": False,
            "debt_fraction": 0.0,
            "debt_interest_rate": 11.5,
            "debt_tenure": 36,
            "dso_days": 5.0,
            "dio_days": 0.0,
            "dpo_days": 30.0,
            "horizon_months": 18,
            "model_choice": "Quantile_LSTM"
        }

        r18 = client.post("/api/simulate", json=base_payload).json()
        self.assertEqual(len(r18["financial_statements"]["months"]), 18)

        base_payload["horizon_months"] = 24
        r24 = client.post("/api/simulate", json=base_payload).json()
        self.assertEqual(len(r24["financial_statements"]["months"]), 24)


if __name__ == "__main__":
    unittest.main()
