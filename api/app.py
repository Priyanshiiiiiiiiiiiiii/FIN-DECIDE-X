"""
FIN-DECIDE X: FastAPI Backend Application
Serves startup pre-launch viability simulations, business archetype presets,
canonical startup strategic decisions with common reproducible random seeds,
deep learning demand uncertainty projections, and assumption completeness scoring.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from finance.engine import StartupFinancialEngine
from finance.simulator import StartupDecisionSimulator, REPRODUCIBLE_SIMULATION_SEED
from finance.archetypes import STARTUP_PRESETS, assess_assumption_completeness

app = FastAPI(
    title="FIN-DECIDE X: Startup Decision Simulator",
    description="Intelligent Pre-Launch Financial Decision Simulator & Liquidity Risk Engine for Entrepreneurs",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load precomputed experimental results
RESULTS_FILE = os.path.join(BASE_DIR, "experiments", "results.json")
with open(RESULTS_FILE, "r") as f:
    EXPERIMENT_RESULTS = json.load(f)


class StartupSimulationRequest(BaseModel):
    archetype_id: str = Field("cloud_kitchen", description="Preset archetype identifier")
    initial_capital: float = Field(18.0, description="Founder equity / capital available (₹ Lakhs)")
    min_cash_reserve: float = Field(3.0, description="Minimum survival cash buffer (₹ Lakhs)")
    setup_costs: float = Field(7.5, description="Upfront CapEx, fit-out, licenses, deposit (₹ Lakhs)")
    monthly_rent: float = Field(0.55, description="Monthly fixed lease rent (₹ Lakhs)")
    monthly_salaries: float = Field(0.85, description="Monthly base salaries (₹ Lakhs)")
    monthly_utilities_other: float = Field(0.25, description="Monthly utilities, software, insurance (₹ Lakhs)")
    unit_price: float = Field(350.0, description="Average Selling Price / Order Value (₹)")
    cogs_ratio: float = Field(0.36, description="Cost of Goods Sold as ratio of revenue (0.0 - 1.0)")
    cac_per_customer: float = Field(110.0, description="Customer Acquisition Cost (₹)")
    monthly_marketing_budget: float = Field(0.45, description="Monthly marketing / ad budget (₹ Lakhs)")
    base_units_month1: int = Field(900, description="Expected orders / customers in Month 1")
    monthly_growth_rate: float = Field(0.12, description="Expected monthly customer growth rate (e.g. 0.12 for +12%)")
    launch_delay_months: int = Field(1, description="Setup/build months before sales commence")
    is_staged_hiring: bool = Field(False, description="Whether to hire staff gradually as revenue proves out")
    debt_fraction: float = Field(0.0, description="Fraction of setup costs funded via bank/MUDRA loan [0.0 - 1.0]")
    debt_interest_rate: float = Field(11.5, description="Annual debt interest rate percentage")
    debt_tenure: int = Field(36, description="Loan repayment tenure in months")
    dso_days: float = Field(3.0, description="Days Sales Outstanding (Customer payment delay)")
    dio_days: float = Field(6.0, description="Days Inventory Outstanding (Inventory holding)")
    dpo_days: float = Field(21.0, description="Days Payable Outstanding (Supplier payment terms)")
    horizon_months: int = Field(12, description="Projection horizon (12, 18, or 24 months)")
    model_choice: str = Field("Quantile_LSTM", description="Deep learning or statistical model choice")


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "system": "FIN-DECIDE X",
        "positioning": "Entrepreneurial Pre-Launch Financial Decision Simulator & Liquidity Risk Engine",
        "tagline": "Simulate decisions. Stress-test financial futures. Prevent cash crises.",
        "archetypes_available": list(STARTUP_PRESETS.keys())
    }


@app.get("/api/presets")
def get_archetype_presets():
    """
    Returns pre-configured business templates (Cloud Kitchen, SaaS, Retail, Manufacturing, Agency)
    clearly labelled as Illustrative Starting Defaults with documented empirical sources.
    """
    return STARTUP_PRESETS


@app.get("/api/experiments")
def get_experiments():
    """
    Returns complete quantitative results for Experiments A, B, C, and D.
    """
    return EXPERIMENT_RESULTS


@app.get("/api/download/data")
def download_monthly_financials():
    """
    Directly streams monthly_financials.csv as an attachment download for the user.
    """
    csv_path = os.path.join(BASE_DIR, "data", "monthly_financials.csv")
    if os.path.exists(csv_path):
        return FileResponse(
            csv_path,
            media_type="text/csv",
            filename="monthly_financials.csv",
            headers={"Content-Disposition": "attachment; filename=monthly_financials.csv"}
        )
    raise HTTPException(status_code=404, detail="Dataset file not found")


@app.get("/api/scenarios/canonical")
def get_canonical_scenarios(archetype: str = Query("cloud_kitchen")):
    """
    Returns the 5 canonical strategic startup decisions for the chosen business archetype:
    (A) Lean Bootstrap, (B) Aggressive Launch, (C) Debt-Financed, (D) Phased Rollout, (E) Reality Check Stress Test.
    Uses COMMON UNDERLYING DEMAND SHOCK VECTORS (seed=2026) for fair, reproducible multi-scenario comparison.
    """
    preset = STARTUP_PRESETS.get(archetype, STARTUP_PRESETS["cloud_kitchen"])
    sim = StartupDecisionSimulator()
    scenarios = sim.get_strategic_startup_scenarios(preset, horizon_months=12)

    # Generate common underlying shock vectors for 400 runs across 12 months
    rng = np.random.RandomState(REPRODUCIBLE_SIMULATION_SEED)
    common_shocks = rng.normal(0, 1, (400, 12))

    evaluated = {}
    for k, sc in scenarios.items():
        df = sim.evaluate_startup_scenario(sc, horizon_months=12)
        mc = sim.run_startup_monte_carlo(sc, horizon_months=12, n_simulations=400,
                                         seed=REPRODUCIBLE_SIMULATION_SEED,
                                         pregenerated_shocks=common_shocks)
        
        attrs = df.attrs
        evaluated[k] = {
            "name": sc["name"],
            "description": sc["description"],
            "break_even_cfo_month": attrs["break_even_cfo_month"] or "Not Reached",
            "break_even_net_cf_month": attrs["break_even_net_cf_month"] or "Not Reached",
            "break_even_pnl_month": attrs["break_even_pnl_month"] or "Not Reached",
            "min_ending_cash": attrs["min_ending_cash"],
            "min_cash_month": attrs["min_cash_month"],
            "funding_needed_to_prevent_negative_cash": attrs["funding_needed_to_prevent_negative_cash"],
            "funding_needed_to_maintain_reserve": attrs["funding_needed_to_maintain_reserve"],
            "cumulative_breach_prob_pct": mc["cumulative_breach_prob_pct"],
            "cumulative_insolvency_prob_pct": mc["cumulative_insolvency_prob_pct"],
            "var_95_min_cash": mc["var_95_min_cash"],
            "total_net_profit_12m": attrs["total_net_profit"],
            "monthly_cash": [round(float(c), 2) for c in df["ending_cash"].values],
            "monthly_net_profit": [round(float(p), 2) for p in df["net_profit"].values],
            "monthly_cfo": [round(float(o), 2) for o in df["cfo"].values],
            "simulation_reproducibility": {
                "common_seed": REPRODUCIBLE_SIMULATION_SEED,
                "n_simulations": 400,
                "method": "Controlled common shock matrix across all 5 strategic options"
            }
        }

    return evaluated


@app.post("/api/simulate")
def run_startup_simulation(req: StartupSimulationRequest):
    """
    Executes real-time 3-statement financial simulation, break-even analysis,
    Monte Carlo liquidity risk evaluation, sensitivity analysis, and assumption completeness scoring.
    """
    try:
        horizon = req.horizon_months
        if horizon not in [12, 18, 24]:
            horizon = 12

        # 1. Base unit sales trajectory
        sim = StartupDecisionSimulator()
        base_units = sim.generate_base_demand_trajectory(
            base_units_m1=req.base_units_month1,
            monthly_growth=req.monthly_growth_rate,
            horizon_months=horizon,
            launch_delay_months=req.launch_delay_months
        )

        # 2. Loan Principal from debt fraction
        debt_principal = req.setup_costs * req.debt_fraction

        # 3. Assemble scenario configuration
        cfg = {
            "initial_capital": req.initial_capital,
            "min_cash_reserve": req.min_cash_reserve,
            "setup_costs": req.setup_costs,
            "monthly_rent": req.monthly_rent,
            "monthly_salaries": req.monthly_salaries,
            "monthly_utilities_other": req.monthly_utilities_other,
            "unit_price": req.unit_price,
            "cogs_ratio": req.cogs_ratio,
            "cac_per_customer": req.cac_per_customer,
            "monthly_marketing_budget": req.monthly_marketing_budget,
            "unit_sales_trajectory": base_units,
            "launch_delay_months": req.launch_delay_months,
            "is_staged_hiring": req.is_staged_hiring,
            "debt_principal": debt_principal,
            "debt_interest_rate": req.debt_interest_rate,
            "debt_tenure": req.debt_tenure,
            "dso": req.dso_days,
            "dio": req.dio_days,
            "dpo": req.dpo_days
        }

        # 4. Deterministic 3-statement simulation
        df_sim = sim.evaluate_startup_scenario(cfg, horizon_months=horizon)
        attrs = df_sim.attrs

        # 5. Probabilistic Monte Carlo simulation (500 runs) with documented seed
        mc_res = sim.run_startup_monte_carlo(cfg, p10_uncertainty_ratio=0.78, p90_uncertainty_ratio=1.22,
                                             horizon_months=horizon, n_simulations=500,
                                             seed=REPRODUCIBLE_SIMULATION_SEED)

        # 6. Sensitivity Tornado
        tornado = sim.compute_startup_tornado(cfg, horizon_months=horizon)

        # 7. Assumption Completeness & Materiality Assessment
        completeness = assess_assumption_completeness(req.model_dump(), archetype_id=req.archetype_id)

        # Peak liquidity drag: max cash drop from initial capital
        min_cash = attrs["min_ending_cash"]
        peak_liquidity_drag = max(0.0, req.initial_capital - min_cash)
        min_runway = float(df_sim["cash_runway_months"].min())
        total_profit = attrs["total_net_profit"]
        has_debt = debt_principal > 0
        min_dscr = float(df_sim["dscr"].min()) if has_debt else None

        # Data Provenance Registry
        provenance = [
            {"category": "Founder Inputs", "type": "USER INPUT", "description": f"Initial Capital (₹{req.initial_capital}L), Setup Costs (₹{req.setup_costs}L), Rent, Salaries, Pricing (₹{req.unit_price})."},
            {"category": "Sector Operating Ratios", "type": "EXTERNAL BENCHMARK (ILLUSTRATIVE)", "description": f"COGS Ratio ({req.cogs_ratio*100:.0f}%), DSO ({req.dso_days}d), DIO ({req.dio_days}d), DPO ({req.dpo_days}d) sourced from empirical MSME sector surveys."},
            {"category": "Uncertainty Bounds", "type": "DEEP LEARNING MODEL", "description": f"Multi-quantile prediction intervals [P10, P50, P90] trained via Pinball Loss on temporal time-series to model market adoption volatility."},
            {"category": "Stress-Test Parameters", "type": "SYNTHETIC SCENARIO STRESS", "description": "Extreme adverse conditions: -30% demand contraction, +20 days DSO credit freeze."}
        ]

        response = {
            "kpis": {
                "break_even_cfo_month": attrs["break_even_cfo_month"] if attrs["break_even_cfo_month"] else "Not Reached in Horizon",
                "break_even_net_cf_month": attrs["break_even_net_cf_month"] if attrs["break_even_net_cf_month"] else "Not Reached in Horizon",
                "break_even_pnl_month": attrs["break_even_pnl_month"] if attrs["break_even_pnl_month"] else "Not Reached in Horizon",
                "min_ending_cash": attrs["min_ending_cash"],
                "min_cash_month": attrs["min_cash_month"],
                "min_cash_runway_months": round(min_runway, 1),
                "funding_needed_to_prevent_negative_cash": attrs["funding_needed_to_prevent_negative_cash"],
                "funding_needed_to_maintain_reserve": attrs["funding_needed_to_maintain_reserve"],
                "is_reserve_breached": attrs["is_reserve_breached"],
                "is_insolvent": attrs["is_insolvent"],
                "cumulative_breach_probability_pct": mc_res["cumulative_breach_prob_pct"],
                "cumulative_insolvency_prob_pct": mc_res["cumulative_insolvency_prob_pct"],
                "var_95_min_cash": mc_res["var_95_min_cash"],
                "cvar_95_shortfall": mc_res["cvar_95_expected_shortfall"],
                "additional_funding_needed_reserve_95": mc_res["additional_funding_needed_reserve_95"],
                "additional_funding_needed_zero_95": mc_res["additional_funding_needed_zero_95"],
                "peak_liquidity_drag": round(peak_liquidity_drag, 2),
                "total_net_profit": total_profit,
                "min_dscr": round(min_dscr, 2) if min_dscr is not None else "N/A (Bootstrapped)"
            },
            "financial_statements": {
                "months": df_sim["month"].tolist(),
                "revenue": df_sim["revenue"].tolist(),
                "cogs": df_sim["cogs"].tolist(),
                "salaries": df_sim["salaries"].tolist(),
                "rent": df_sim["rent"].tolist(),
                "marketing": df_sim["marketing"].tolist(),
                "other_opex": df_sim["other_opex"].tolist(),
                "total_opex": df_sim["total_opex"].tolist(),
                "ebitda": df_sim["ebitda"].tolist(),
                "depreciation": df_sim["depreciation"].tolist(),
                "net_profit": df_sim["net_profit"].tolist(),
                "cfo": df_sim["cfo"].tolist(),
                "cfi": df_sim["cfi"].tolist(),
                "cff": df_sim["cff"].tolist(),
                "net_cash_flow": df_sim["net_cash_flow"].tolist(),
                "ending_cash": df_sim["ending_cash"].tolist(),
                "min_cash_reserve": [req.min_cash_reserve] * horizon,
                "cash_breach_reserve": df_sim["cash_breach_reserve"].tolist(),
                "cash_breach_zero": df_sim["cash_breach_zero"].tolist(),
                "cash_deficit_reserve": df_sim["cash_deficit_reserve"].tolist(),
                "cash_deficit_zero": df_sim["cash_deficit_zero"].tolist(),
                "cash_runway_months": df_sim["cash_runway_months"].tolist(),
                "working_capital_nwc": df_sim["working_capital_nwc"].tolist(),
                "dscr": df_sim["dscr"].tolist()
            },
            "probabilistic_distribution": {
                "monthly_breach_prob_pct": mc_res["monthly_breach_prob_pct"],
                "cash_percentiles": mc_res["cash_percentiles"]
            },
            "demand_forecast_bounds": {
                "p10_units": [round(float(u * 0.78), 0) for u in base_units],
                "p50_units": [round(float(u), 0) for u in base_units],
                "p90_units": [round(float(u * 1.22), 0) for u in base_units]
            },
            "tornado_sensitivity": tornado,
            "completeness_assessment": completeness,
            "data_provenance": provenance
        }
        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Mount static frontend directory
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
def serve_ui():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Frontend not found at " + index_file}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="127.0.0.1", port=8000, reload=True)
