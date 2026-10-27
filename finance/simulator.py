"""
FIN-DECIDE X: Startup Decision Simulator & Viability Engine
Simulates strategic startup launch decisions (Lean Bootstrap vs. Aggressive Launch vs. Debt-Financed vs. Phased),
executes reproducible Monte Carlo liquidity uncertainty analysis using COMMON UNDERLYING SHOCK VECTORS,
and ranks business survival drivers via Tornado sensitivity.

REPRODUCIBILITY REQUIREMENT:
When comparing launch strategies, identical stochastic paths (same random seed and demand shock matrix)
are applied across all scenarios to ensure controlled, fair comparison.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from finance.engine import StartupFinancialEngine

# Documented fixed simulation seed for reproducible multi-scenario benchmarking
REPRODUCIBLE_SIMULATION_SEED = 2026

class StartupDecisionSimulator:
    def __init__(self, engine: StartupFinancialEngine = None):
        self.engine = engine or StartupFinancialEngine()

    def generate_base_demand_trajectory(
        self,
        base_units_m1: float = 900.0,
        monthly_growth: float = 0.12,
        horizon_months: int = 12,
        launch_delay_months: int = 1,
        seasonal_weights: np.ndarray = None
    ) -> np.ndarray:
        """
        Generates baseline startup demand ramp-up curve (units sold per month).
        """
        units = np.zeros(horizon_months)
        for i in range(horizon_months):
            if i >= launch_delay_months:
                active_m = i - launch_delay_months
                u = float(base_units_m1) * ((1.0 + float(monthly_growth)) ** active_m)
                if seasonal_weights is not None and len(seasonal_weights) > i:
                    u *= seasonal_weights[i]
                units[i] = u
        return units

    def get_strategic_startup_scenarios(self, base_cfg: Dict[str, Any], horizon_months: int = 12) -> Dict[str, Dict[str, Any]]:
        """
        Constructs the 5 foundational strategic choices for a prospective entrepreneur:
        - Scenario A: Lean Bootstrap (Start Small)
        - Scenario B: Aggressive Launch (Start Large)
        - Scenario C: Debt-Assisted Launch (60% Loan Financed via MUDRA/Bank)
        - Scenario D: Phased Rollout (Staged Hiring & Staged CapEx)
        - Scenario E: Founder Reality Check (Severe Adverse Stress-Test)
        """
        base_units = self.generate_base_demand_trajectory(
            base_units_m1=base_cfg.get("base_units_month1", 800),
            monthly_growth=base_cfg.get("monthly_growth_rate", 0.10),
            horizon_months=horizon_months,
            launch_delay_months=base_cfg.get("launch_delay_months", 1)
        )

        p = float(base_cfg.get("unit_price", 350.0))
        cogs_r = float(base_cfg.get("cogs_ratio", 0.36))
        setup_c = float(base_cfg.get("setup_costs", 8.0))
        rent = float(base_cfg.get("monthly_rent", 0.60))
        sal = float(base_cfg.get("monthly_salaries", 0.90))
        mkt = float(base_cfg.get("monthly_marketing_budget", 0.40))
        cac = float(base_cfg.get("cac_per_customer", 120.0))
        dso = float(base_cfg.get("dso_days", 7.0))
        dio = float(base_cfg.get("dio_days", 15.0))
        dpo = float(base_cfg.get("dpo_days", 21.0))
        init_cap = float(base_cfg.get("initial_capital", 20.0))
        min_res = float(base_cfg.get("min_cash_reserve", 3.0))

        # 1. Scenario A: Lean Bootstrap (Start Small)
        scen_a = {
            "name": "Scenario A: Lean Bootstrap (Start Small)",
            "description": "Minimal viable footprint. Lower setup CapEx (-35%), lean core team (-25% salaries), 0% debt. Reduces initial cash drag while validating product-market fit.",
            "initial_capital": init_cap,
            "min_cash_reserve": min_res,
            "setup_costs": setup_c * 0.65,
            "monthly_rent": rent * 0.85,
            "monthly_salaries": sal * 0.75,
            "monthly_utilities_other": float(base_cfg.get("monthly_utilities_other", 0.25)) * 0.85,
            "monthly_marketing_budget": mkt * 0.70,
            "cac_per_customer": cac,
            "unit_price": p,
            "cogs_ratio": cogs_r,
            "unit_sales_trajectory": base_units * 0.85,
            "launch_delay_months": max(0, base_cfg.get("launch_delay_months", 1) - 1),
            "is_staged_hiring": False,
            "debt_principal": 0.0,
            "dso": dso, "dio": dio, "dpo": dpo
        }

        # 2. Scenario B: Aggressive Launch (Start Large)
        scen_b = {
            "name": "Scenario B: Aggressive Launch (Start Large)",
            "description": "Premium commercial location, flagship fitout (+30% CapEx), full upfront team (+30% salaries), and aggressive marketing (+50% budget) to capture rapid market share.",
            "initial_capital": init_cap,
            "min_cash_reserve": min_res,
            "setup_costs": setup_c * 1.30,
            "monthly_rent": rent * 1.25,
            "monthly_salaries": sal * 1.30,
            "monthly_utilities_other": float(base_cfg.get("monthly_utilities_other", 0.25)) * 1.25,
            "monthly_marketing_budget": mkt * 1.50,
            "cac_per_customer": cac * 1.15,
            "unit_price": p,
            "cogs_ratio": cogs_r,
            "unit_sales_trajectory": base_units * 1.25,
            "launch_delay_months": base_cfg.get("launch_delay_months", 1) + 1,
            "is_staged_hiring": False,
            "debt_principal": 0.0,
            "dso": dso, "dio": dio, "dpo": dpo
        }

        # 3. Scenario C: Debt / Loan Financed (MUDRA / Bank Loan)
        loan_amount = setup_c * 0.60
        scen_c = {
            "name": "Scenario C: Debt-Financed Launch (60% Loan)",
            "description": f"Fund 60% of setup CapEx (₹{loan_amount:.1f}L) via 3-year term loan @ 11.5% APR. Preserves founder equity for working capital, but introduces monthly EMI obligations.",
            "initial_capital": init_cap,
            "min_cash_reserve": min_res,
            "setup_costs": setup_c,
            "monthly_rent": rent,
            "monthly_salaries": sal,
            "monthly_utilities_other": float(base_cfg.get("monthly_utilities_other", 0.25)),
            "monthly_marketing_budget": mkt,
            "cac_per_customer": cac,
            "unit_price": p,
            "cogs_ratio": cogs_r,
            "unit_sales_trajectory": base_units,
            "launch_delay_months": base_cfg.get("launch_delay_months", 1),
            "is_staged_hiring": False,
            "debt_principal": loan_amount,
            "debt_interest_rate": 11.5,
            "debt_tenure": 36,
            "dso": dso, "dio": dio, "dpo": dpo
        }

        # 4. Scenario D: Phased Rollout (Staged Hiring & Build)
        scen_d = {
            "name": "Scenario D: Phased Rollout (Staged Hiring & Launch)",
            "description": "Staged build. 50% staff hired in M1, remaining hired only in M4 as revenue proves out. Moderates peak cash depletion during vulnerable early months.",
            "initial_capital": init_cap,
            "min_cash_reserve": min_res,
            "setup_costs": setup_c * 0.85,
            "monthly_rent": rent,
            "monthly_salaries": sal,
            "monthly_utilities_other": float(base_cfg.get("monthly_utilities_other", 0.25)),
            "monthly_marketing_budget": mkt * 0.90,
            "cac_per_customer": cac,
            "unit_price": p,
            "cogs_ratio": cogs_r,
            "unit_sales_trajectory": base_units * 0.95,
            "launch_delay_months": base_cfg.get("launch_delay_months", 1),
            "is_staged_hiring": True,
            "debt_principal": 0.0,
            "dso": dso, "dio": dio, "dpo": dpo
        }

        # 5. Scenario E: Founder Reality Check (Severe Adverse Stress Test)
        scen_e = {
            "name": "Scenario E: Founder Reality Check (Stress Test)",
            "description": "Crucial stress test: Customer demand 30% lower than projected, CAC 40% higher, customer payment delayed +20 days, and operating costs inflate +12%.",
            "initial_capital": init_cap,
            "min_cash_reserve": min_res,
            "setup_costs": setup_c * 1.10,
            "monthly_rent": rent * 1.10,
            "monthly_salaries": sal * 1.05,
            "monthly_utilities_other": float(base_cfg.get("monthly_utilities_other", 0.25)) * 1.15,
            "monthly_marketing_budget": mkt * 1.20,
            "cac_per_customer": cac * 1.40,
            "unit_price": p * 0.95,
            "cogs_ratio": cogs_r * 1.08,
            "unit_sales_trajectory": base_units * 0.70,
            "launch_delay_months": base_cfg.get("launch_delay_months", 1) + 1,
            "is_staged_hiring": False,
            "debt_principal": 0.0,
            "dso": dso + 20.0,
            "dio": dio * 1.20,
            "dpo": dpo
        }

        return {
            "Scenario_A": scen_a,
            "Scenario_B": scen_b,
            "Scenario_C": scen_c,
            "Scenario_D": scen_d,
            "Scenario_E": scen_e
        }

    def evaluate_startup_scenario(self, scenario_cfg: Dict[str, Any], horizon_months: int = 12) -> pd.DataFrame:
        """
        Executes financial modeling for a specific startup scenario configuration.
        """
        engine = StartupFinancialEngine(
            initial_capital=scenario_cfg.get("initial_capital", 20.0),
            min_cash_reserve=scenario_cfg.get("min_cash_reserve", 3.0),
            base_dso=scenario_cfg.get("dso", 7.0),
            base_dio=scenario_cfg.get("dio", 15.0),
            base_dpo=scenario_cfg.get("dpo", 21.0)
        )

        return engine.simulate_startup_trajectory(
            horizon_months=horizon_months,
            unit_sales_trajectory=scenario_cfg.get("unit_sales_trajectory"),
            revenue_trajectory=scenario_cfg.get("revenue_trajectory"),
            unit_price=scenario_cfg.get("unit_price", 350.0),
            cogs_ratio=scenario_cfg.get("cogs_ratio", 0.36),
            setup_costs=scenario_cfg.get("setup_costs", 8.0),
            monthly_rent=scenario_cfg.get("monthly_rent", 0.60),
            monthly_salaries=scenario_cfg.get("monthly_salaries", 0.90),
            monthly_utilities_other=scenario_cfg.get("monthly_utilities_other", 0.25),
            cac_per_customer=scenario_cfg.get("cac_per_customer", 120.0),
            monthly_marketing_budget=scenario_cfg.get("monthly_marketing_budget", 0.40),
            launch_delay_months=scenario_cfg.get("launch_delay_months", 0),
            is_staged_hiring=scenario_cfg.get("is_staged_hiring", False),
            debt_principal=scenario_cfg.get("debt_principal", 0.0),
            debt_interest_rate=scenario_cfg.get("debt_interest_rate", 11.5),
            debt_tenure=scenario_cfg.get("debt_tenure", 36),
            dso_override=scenario_cfg.get("dso"),
            dio_override=scenario_cfg.get("dio"),
            dpo_override=scenario_cfg.get("dpo")
        )

    def run_startup_monte_carlo(
        self,
        scenario_cfg: Dict[str, Any],
        p10_uncertainty_ratio: float = 0.78,
        p90_uncertainty_ratio: float = 1.22,
        horizon_months: int = 12,
        n_simulations: int = 500,
        seed: int = REPRODUCIBLE_SIMULATION_SEED,
        pregenerated_shocks: np.ndarray = None
    ) -> Dict[str, Any]:
        """
        Propagates deep-learning demand and payment uncertainty through 500 Monte Carlo runs.
        Uses common underlying random shocks when pregenerated_shocks is provided.
        """
        base_units = scenario_cfg.get("unit_sales_trajectory")
        if base_units is None:
            base_units = self.generate_base_demand_trajectory(horizon_months=horizon_months)

        # Standard deviation implied by [P10, P90] bounds
        sigma = np.maximum(0.05, (p90_uncertainty_ratio - p10_uncertainty_ratio) / (2 * 1.28))

        if pregenerated_shocks is not None and pregenerated_shocks.shape == (n_simulations, horizon_months):
            demand_noises = pregenerated_shocks
        else:
            rng = np.random.RandomState(seed)
            demand_noises = rng.normal(0, 1, (n_simulations, horizon_months))

        rng_dso = np.random.RandomState(seed + 1)
        dso_noises = rng_dso.normal(0, 3.5, n_simulations)

        all_cash = np.zeros((n_simulations, horizon_months))
        all_profits = np.zeros((n_simulations, horizon_months))
        breach_reserve_matrix = np.zeros((n_simulations, horizon_months), dtype=bool)
        breach_zero_matrix = np.zeros((n_simulations, horizon_months), dtype=bool)

        for s in range(n_simulations):
            sim_units = base_units * np.exp(sigma * demand_noises[s, :])
            base_dso = scenario_cfg.get("dso", 7.0)
            sim_dso = max(1.0, base_dso + dso_noises[s])

            df_sim = self.evaluate_startup_scenario({
                **scenario_cfg,
                "unit_sales_trajectory": sim_units,
                "dso": sim_dso
            }, horizon_months=horizon_months)

            all_cash[s, :] = df_sim["ending_cash"].values
            all_profits[s, :] = df_sim["net_profit"].values
            breach_reserve_matrix[s, :] = df_sim["cash_breach_reserve"].values
            breach_zero_matrix[s, :] = df_sim["cash_breach_zero"].values

        monthly_breach_reserve_pct = np.mean(breach_reserve_matrix, axis=0) * 100.0
        cumulative_breach_reserve_pct = float(np.mean(np.any(breach_reserve_matrix, axis=1)) * 100.0)
        cumulative_insolvency_pct = float(np.mean(np.any(breach_zero_matrix, axis=1)) * 100.0)

        p5 = np.percentile(all_cash, 5, axis=0)
        p25 = np.percentile(all_cash, 25, axis=0)
        p50 = np.percentile(all_cash, 50, axis=0)
        p75 = np.percentile(all_cash, 75, axis=0)
        p95 = np.percentile(all_cash, 95, axis=0)

        min_cash_per_run = np.min(all_cash, axis=1)
        var_95 = float(np.percentile(min_cash_per_run, 5))
        cvar_95 = float(np.mean(min_cash_per_run[min_cash_per_run <= var_95]))

        min_reserve = scenario_cfg.get("min_cash_reserve", 3.0)
        funding_needed_reserve_95 = max(0.0, float(min_reserve - var_95))
        funding_needed_zero_95 = max(0.0, float(-var_95))

        return {
            "reproducible_seed": seed,
            "cumulative_breach_prob_pct": round(cumulative_breach_reserve_pct, 1),
            "cumulative_insolvency_prob_pct": round(cumulative_insolvency_pct, 1),
            "monthly_breach_prob_pct": [round(float(x), 1) for x in monthly_breach_reserve_pct],
            "var_95_min_cash": round(var_95, 2),
            "cvar_95_expected_shortfall": round(cvar_95, 2),
            "additional_funding_needed_reserve_95": round(funding_needed_reserve_95, 2),
            "additional_funding_needed_zero_95": round(funding_needed_zero_95, 2),
            "expected_total_profit": round(float(np.mean(np.sum(all_profits, axis=1))), 2),
            "cash_percentiles": {
                "p5": [round(float(x), 2) for x in p5],
                "p25": [round(float(x), 2) for x in p25],
                "p50": [round(float(x), 2) for x in p50],
                "p75": [round(float(x), 2) for x in p75],
                "p95": [round(float(x), 2) for x in p95]
            }
        }

    def compute_startup_tornado(self, scenario_cfg: Dict[str, Any], horizon_months: int = 12) -> List[Dict[str, Any]]:
        """
        Ranks which assumptions and decisions have the largest effect on startup survival (Minimum Cash Balance).
        """
        tornado = []

        # 1. Customer Demand Adoption (+30% vs -30%)
        u = scenario_cfg.get("unit_sales_trajectory")
        if u is not None:
            c_high = self.evaluate_startup_scenario({**scenario_cfg, "unit_sales_trajectory": u * 1.30}, horizon_months)["ending_cash"].min()
            c_low = self.evaluate_startup_scenario({**scenario_cfg, "unit_sales_trajectory": u * 0.70}, horizon_months)["ending_cash"].min()
            tornado.append({
                "parameter": "Customer Demand / Orders",
                "low_case": "-30% Demand Slump",
                "high_case": "+30% Strong Adoption",
                "min_cash_low": round(float(c_low), 2),
                "min_cash_high": round(float(c_high), 2),
                "swing": round(abs(float(c_high) - float(c_low)), 2)
            })

        # 2. Product Unit Pricing (+15% vs -15%)
        p = scenario_cfg.get("unit_price", 350.0)
        c_high = self.evaluate_startup_scenario({**scenario_cfg, "unit_price": p * 1.15}, horizon_months)["ending_cash"].min()
        c_low = self.evaluate_startup_scenario({**scenario_cfg, "unit_price": p * 0.85}, horizon_months)["ending_cash"].min()
        tornado.append({
            "parameter": "Unit Selling Price (₹)",
            "low_case": "-15% Discounting Pressure",
            "high_case": "+15% Premium Pricing",
            "min_cash_low": round(float(c_low), 2),
            "min_cash_high": round(float(c_high), 2),
            "swing": round(abs(float(c_high) - float(c_low)), 2)
        })

        # 3. Monthly Fixed Rent (+25% vs -20%)
        rent = scenario_cfg.get("monthly_rent", 0.60)
        c_high = self.evaluate_startup_scenario({**scenario_cfg, "monthly_rent": rent * 0.80}, horizon_months)["ending_cash"].min()
        c_low = self.evaluate_startup_scenario({**scenario_cfg, "monthly_rent": rent * 1.25}, horizon_months)["ending_cash"].min()
        tornado.append({
            "parameter": "Commercial Lease Rent",
            "low_case": "+25% Higher Rent Lease",
            "high_case": "-20% Negotiated Lean Rent",
            "min_cash_low": round(float(c_low), 2),
            "min_cash_high": round(float(c_high), 2),
            "swing": round(abs(float(c_high) - float(c_low)), 2)
        })

        # 4. Customer Acquisition Cost (CAC) (+40% vs -30%)
        cac = scenario_cfg.get("cac_per_customer", 120.0)
        c_high = self.evaluate_startup_scenario({**scenario_cfg, "cac_per_customer": cac * 0.70}, horizon_months)["ending_cash"].min()
        c_low = self.evaluate_startup_scenario({**scenario_cfg, "cac_per_customer": cac * 1.40}, horizon_months)["ending_cash"].min()
        tornado.append({
            "parameter": "Customer Acquisition Cost (CAC)",
            "low_case": "+40% Expensive CAC",
            "high_case": "-30% Viral / Organic CAC",
            "min_cash_low": round(float(c_low), 2),
            "min_cash_high": round(float(c_high), 2),
            "swing": round(abs(float(c_high) - float(c_low)), 2)
        })

        # 5. Customer Payment Lag (DSO) (+15 days lag)
        dso = scenario_cfg.get("dso", 7.0)
        c_high = self.evaluate_startup_scenario({**scenario_cfg, "dso": max(1.0, dso - 5.0)}, horizon_months)["ending_cash"].min()
        c_low = self.evaluate_startup_scenario({**scenario_cfg, "dso": dso + 15.0}, horizon_months)["ending_cash"].min()
        tornado.append({
            "parameter": "Customer Payment Delay (DSO)",
            "low_case": "+15 Days Collection Delay",
            "high_case": "-5 Days Immediate Collection",
            "min_cash_low": round(float(c_low), 2),
            "min_cash_high": round(float(c_high), 2),
            "swing": round(abs(float(c_high) - float(c_low)), 2)
        })

        # 6. COGS / Variable Margin Inflation (+6% COGS compression)
        cogs = scenario_cfg.get("cogs_ratio", 0.36)
        c_high = self.evaluate_startup_scenario({**scenario_cfg, "cogs_ratio": max(0.05, cogs - 0.04)}, horizon_months)["ending_cash"].min()
        c_low = self.evaluate_startup_scenario({**scenario_cfg, "cogs_ratio": min(0.85, cogs + 0.06)}, horizon_months)["ending_cash"].min()
        tornado.append({
            "parameter": "COGS / Supplier Material Costs",
            "low_case": "+6% Margin Compression",
            "high_case": "-4% Wholesale Discounts",
            "min_cash_low": round(float(c_low), 2),
            "min_cash_high": round(float(c_high), 2),
            "swing": round(abs(float(c_high) - float(c_low)), 2)
        })

        tornado.sort(key=lambda x: x["swing"], reverse=True)
        return tornado


# Backward compatibility alias
DecisionSimulator = StartupDecisionSimulator
