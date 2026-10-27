"""
FIN-DECIDE X: Business Archetypes & Sector Presets Library
Provides documented, illustrative default starting templates for 5 major business categories:
1. Cloud Kitchen / F&B
2. B2B / B2C SaaS Platform
3. Retail Store / Boutique
4. Light Manufacturing & Assembly
5. Digital Agency & Professional Services

CRITICAL TRANSPARENCY REQUIREMENT:
All preset values are labelled as 'Illustrative Defaults' derived from sector surveys
(e.g. Swiggy/Zomato partner reports, Stripe Atlas SaaS metrics, CII MSME trade reports).
Every assumption is fully editable by the user.
Includes a materiality assessment evaluating which unconfirmed assumptions carry highest risk.
"""

from typing import Dict, Any, List

STARTUP_PRESETS: Dict[str, Dict[str, Any]] = {
    "cloud_kitchen": {
        "id": "cloud_kitchen",
        "name": "Cloud Kitchen / F&B Delivery",
        "category": "Food & Beverage",
        "tagline": "Commercial kitchen setup, online aggregator orders, rapid inventory turnover",
        "is_illustrative_default": True,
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
        "dso_days": 3.0,
        "dio_days": 6.0,
        "dpo_days": 21.0,
        "launch_delay_months": 1,
        "data_provenance": {
            "status": "Illustrative Starting Default",
            "benchmark_source": "Aggregated estimates from Tier-1 Indian Cloud Kitchen operator surveys & food delivery partner unit economics",
            "verifiable_reference": "NRAI (National Restaurant Association of India) Food Services Report & Swiggy Restaurant Partner Cost Frameworks",
            "caution": "Actual kitchen fit-out and lease security deposits vary significantly by city micro-market."
        },
        "materiality_ratings": {
            "monthly_rent": "HIGH",
            "unit_price": "CRITICAL",
            "cogs_ratio": "CRITICAL",
            "base_units_month1": "CRITICAL",
            "dso_days": "LOW (aggregator settlement typically 3-5 days)",
            "dio_days": "MEDIUM (spoilage risk for fresh produce)"
        }
    },
    "saas_startup": {
        "id": "saas_startup",
        "name": "B2B SaaS / Software Platform",
        "category": "Technology & Software",
        "tagline": "Monthly recurring revenue (MRR), high developer salaries, zero physical inventory",
        "is_illustrative_default": True,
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
        "dso_days": 5.0,
        "dio_days": 0.0,
        "dpo_days": 30.0,
        "launch_delay_months": 2,
        "data_provenance": {
            "status": "Illustrative Starting Default",
            "benchmark_source": "Early-stage SaaS benchmarks from Stripe Atlas, SaaS Capital index, and OpenView expansion reports",
            "verifiable_reference": "SaaS Capital Private SaaS Company Growth Benchmark & Bessemer Cloud Index",
            "caution": "Customer acquisition cost (CAC) and developer payroll are highly volatile in early stages."
        },
        "materiality_ratings": {
            "monthly_salaries": "CRITICAL",
            "cac_per_customer": "CRITICAL",
            "monthly_growth_rate": "CRITICAL",
            "unit_price": "HIGH",
            "dso_days": "LOW (credit card / Stripe recurring payments)",
            "dio_days": "NONE (zero physical inventory)"
        }
    },
    "retail_store": {
        "id": "retail_store",
        "name": "Retail Store / Specialty Boutique",
        "category": "Offline Commerce",
        "tagline": "Prime commercial foot-traffic, high interior fitout, upfront bulk inventory",
        "is_illustrative_default": True,
        "initial_capital": 30.0,
        "min_cash_reserve": 5.0,
        "setup_costs": 12.0,
        "monthly_rent": 1.10,
        "monthly_salaries": 0.65,
        "monthly_utilities_other": 0.20,
        "unit_price": 1200.0,
        "cogs_ratio": 0.48,
        "cac_per_customer": 180.0,
        "monthly_marketing_budget": 0.35,
        "base_units_month1": 320,
        "monthly_growth_rate": 0.08,
        "dso_days": 2.0,
        "dio_days": 45.0,
        "dpo_days": 30.0,
        "launch_delay_months": 1,
        "data_provenance": {
            "status": "Illustrative Starting Default",
            "benchmark_source": "Retailers Association of India (RAI) High-Street Store Setup and Working Capital Cost Analyses",
            "verifiable_reference": "RAI Indian Retail Operating Cost Surveys & CBRE High Street Lease Indices",
            "caution": "Lease lock-in, fit-out depreciation, and dead stock holding represent severe capital traps."
        },
        "materiality_ratings": {
            "monthly_rent": "CRITICAL",
            "setup_costs": "CRITICAL",
            "dio_days": "HIGH (working capital tied in unsold inventory)",
            "cogs_ratio": "HIGH",
            "dso_days": "LOW (immediate point-of-sale customer payment)"
        }
    },
    "manufacturing_unit": {
        "id": "manufacturing_unit",
        "name": "Light Manufacturing & Assembly",
        "category": "Industrial & Hardware",
        "tagline": "Industrial machinery, wholesale distribution, distributor trade credit (DSO 50d)",
        "is_illustrative_default": True,
        "initial_capital": 45.0,
        "min_cash_reserve": 8.0,
        "setup_costs": 18.0,
        "monthly_rent": 0.85,
        "monthly_salaries": 1.40,
        "monthly_utilities_other": 0.45,
        "unit_price": 750.0,
        "cogs_ratio": 0.56,
        "cac_per_customer": 450.0,
        "monthly_marketing_budget": 0.30,
        "base_units_month1": 700,
        "monthly_growth_rate": 0.10,
        "dso_days": 50.0,
        "dio_days": 35.0,
        "dpo_days": 35.0,
        "launch_delay_months": 2,
        "data_provenance": {
            "status": "Illustrative Starting Default",
            "benchmark_source": "Ministry of MSME & CII Light Engineering SME Industrial Cost Survey",
            "verifiable_reference": "MSME Annual Performance & Credit Rating Scheme Operating Profiles",
            "caution": "Receivables credit terms to distributors (DSO 45-60 days) create acute cash lags."
        },
        "materiality_ratings": {
            "dso_days": "CRITICAL (trade credit delays can trigger insolvency)",
            "setup_costs": "CRITICAL (capital machinery commitment)",
            "cogs_ratio": "CRITICAL (raw material inflation vulnerability)",
            "monthly_salaries": "HIGH"
        }
    },
    "service_agency": {
        "id": "service_agency",
        "name": "Digital Agency & Professional Services",
        "category": "Knowledge Services",
        "tagline": "Low upfront CapEx, client retainer invoices, 45-day payment cycles",
        "is_illustrative_default": True,
        "initial_capital": 12.0,
        "min_cash_reserve": 2.5,
        "setup_costs": 2.2,
        "monthly_rent": 0.30,
        "monthly_salaries": 1.35,
        "monthly_utilities_other": 0.18,
        "unit_price": 40000.0,
        "cogs_ratio": 0.12,
        "cac_per_customer": 7500.0,
        "monthly_marketing_budget": 0.30,
        "base_units_month1": 3,
        "monthly_growth_rate": 0.14,
        "dso_days": 45.0,
        "dio_days": 0.0,
        "dpo_days": 15.0,
        "launch_delay_months": 0,
        "data_provenance": {
            "status": "Illustrative Starting Default",
            "benchmark_source": "B2B Marketing & Professional Services Agency Profitability Standards",
            "verifiable_reference": "NASSCOM SME & Ad Agencies Association Benchmarking Metrics",
            "caution": "Client payment delays and retainer cancellations directly determine survival."
        },
        "materiality_ratings": {
            "monthly_salaries": "CRITICAL",
            "dso_days": "CRITICAL (B2B client invoice delays)",
            "unit_price": "HIGH (retainer size)",
            "dio_days": "NONE"
        }
    }
}


def assess_assumption_completeness(user_inputs: Dict[str, Any], archetype_id: str = "cloud_kitchen") -> Dict[str, Any]:
    """
    Evaluates whether the founder has customized key assumptions vs. relying on illustrative defaults.
    Highlights missing high-materiality assumptions that materially affect simulation reliability.
    """
    preset = STARTUP_PRESETS.get(archetype_id, STARTUP_PRESETS["cloud_kitchen"])
    key_fields = [
        "initial_capital", "setup_costs", "monthly_rent", "monthly_salaries",
        "unit_price", "cogs_ratio", "cac_per_customer", "base_units_month1",
        "monthly_growth_rate", "dso_days"
    ]
    
    customized_fields = []
    default_fields = []
    critical_unconfirmed = []

    for field in key_fields:
        user_val = user_inputs.get(field)
        default_val = preset.get(field)
        
        # Consider customized if explicitly provided and different from default
        if user_val is not None and abs(float(user_val) - float(default_val)) > 1e-4:
            customized_fields.append(field)
        else:
            default_fields.append(field)
            rating = preset.get("materiality_ratings", {}).get(field, "MEDIUM")
            if "CRITICAL" in rating or "HIGH" in rating:
                critical_unconfirmed.append({
                    "field": field,
                    "default_value": default_val,
                    "materiality": rating,
                    "impact_explanation": f"Relying on default for {field} significantly alters break-even and cash trough projections."
                })

    completeness_score = round((len(customized_fields) / len(key_fields)) * 100.0, 1)
    
    if completeness_score >= 70.0:
        confidence_label = "High Confidence (Thoroughly Tailored)"
    elif completeness_score >= 30.0:
        confidence_label = "Moderate Confidence (Partially Customized)"
    else:
        confidence_label = "Preliminary Simulation (Heavy Default Reliance)"

    return {
        "completeness_score_pct": completeness_score,
        "confidence_level": confidence_label,
        "is_preliminary": completeness_score < 40.0,
        "customized_count": len(customized_fields),
        "default_count": len(default_fields),
        "critical_unconfirmed_assumptions": critical_unconfirmed
    }
