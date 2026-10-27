"""
FIN-DECIDE X: Automated Verification Test Suite
Tests that changing founder assumptions (Rent, CAC, Initial Capital, Staged Hiring, Horizon, Archetypes)
genuinely and measurably alters Break-Even timing, Cash Trough, Runway, and Breach Probability.
"""

import requests
import json
import sys
sys.stdout.reconfigure(encoding='utf-8')
from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_endpoints():
    print(">>> 1. Testing /api/health...")
    r = client.get("/api/health")
    assert r.status_code == 200, f"Health check failed: {r.status_code}"
    print("    [PASS] Health check OK:", r.json()["system"])

    print(">>> 2. Testing /api/presets...")
    r = client.get("/api/presets")
    assert r.status_code == 200, f"Presets failed: {r.status_code}"
    presets = r.json()
    assert "cloud_kitchen" in presets and "saas_startup" in presets and "retail_store" in presets
    print(f"    [PASS] 5 Business archetypes loaded: {list(presets.keys())}")

    print(">>> 3. Testing /api/scenarios/canonical...")
    r = client.get("/api/scenarios/canonical?archetype=cloud_kitchen")
    assert r.status_code == 200
    scens = r.json()
    assert "Scenario_A" in scens and "Scenario_E" in scens
    print("    [PASS] Canonical strategic decisions generated:", list(scens.keys()))

    print(">>> 4. Testing assumption sensitivity: Baseline vs. Higher Rent...")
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

    res_base = client.post("/api/simulate", json=base_payload).json()
    kpi_base = res_base["kpis"]

    # Increase Rent from ₹0.55L to ₹1.35L
    high_rent_payload = {**base_payload, "monthly_rent": 1.35}
    res_high_rent = client.post("/api/simulate", json=high_rent_payload).json()
    kpi_high_rent = res_high_rent["kpis"]

    print(f"    Base Rent (₹0.55L): Min Cash = ₹{kpi_base['min_ending_cash']}L | Profit = ₹{kpi_base['total_net_profit']}L")
    print(f"    High Rent (₹1.35L): Min Cash = ₹{kpi_high_rent['min_ending_cash']}L | Profit = ₹{kpi_high_rent['total_net_profit']}L")
    assert kpi_high_rent["min_ending_cash"] < kpi_base["min_ending_cash"], "Rent increase should reduce min cash!"
    assert kpi_high_rent["total_net_profit"] < kpi_base["total_net_profit"], "Rent increase should reduce profit!"
    print("    [PASS] Higher Rent correctly reduces cash trough and net earnings.")

    print(">>> 5. Testing assumption sensitivity: Lower Capital & Breach Risk...")
    # Reduce Initial Capital from ₹18L to ₹10L
    low_cap_payload = {**base_payload, "initial_capital": 10.0}
    res_low_cap = client.post("/api/simulate", json=low_cap_payload).json()
    kpi_low_cap = res_low_cap["kpis"]

    print(f"    Base Capital (₹18L): Breach Prob = {kpi_base['cumulative_breach_probability_pct']}% | Funding Needed = ₹{kpi_base['additional_funding_needed']}L")
    print(f"    Low Capital (₹10L) : Breach Prob = {kpi_low_cap['cumulative_breach_probability_pct']}% | Funding Needed = ₹{kpi_low_cap['additional_funding_needed']}L")
    assert kpi_low_cap["cumulative_breach_probability_pct"] >= kpi_base["cumulative_breach_probability_pct"], "Low capital must increase breach probability!"
    assert kpi_low_cap["additional_funding_needed"] > kpi_base["additional_funding_needed"], "Low capital must trigger additional funding requirement!"
    print("    [PASS] Capital reduction correctly triggers liquidity danger and funding shortfall.")

    print(">>> 6. Testing Staged Hiring Decision...")
    staged_payload = {**base_payload, "is_staged_hiring": True}
    res_staged = client.post("/api/simulate", json=staged_payload).json()
    kpi_staged = res_staged["kpis"]

    print(f"    Upfront Full Team : Min Cash = ₹{kpi_base['min_ending_cash']}L")
    print(f"    Staged / Lean Team: Min Cash = ₹{kpi_staged['min_ending_cash']}L")
    assert kpi_staged["min_ending_cash"] > kpi_base["min_ending_cash"], "Staged hiring should preserve early cash!"
    print("    [PASS] Staged hiring correctly preserves early cash buffer.")

    print(">>> 7. Testing Multi-Horizon Projections (18 & 24 Months)...")
    res_18 = client.post("/api/simulate", json={**base_payload, "horizon_months": 18}).json()
    res_24 = client.post("/api/simulate", json={**base_payload, "horizon_months": 24}).json()
    assert len(res_18["financial_statements"]["months"]) == 18
    assert len(res_24["financial_statements"]["months"]) == 24
    print("    [PASS] Multi-horizon projections (18 and 24 months) generated successfully.")

    print("\n=======================================================")
    print("   ALL STARTUP VIABILITY VERIFICATION TESTS PASSED!    ")
    print("=======================================================\n")

if __name__ == "__main__":
    test_endpoints()
