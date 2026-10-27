"""
FIN-DECIDE X: Rigorous Startup Financial Engine
Implements mathematically auditable 3-statement corporate accounting:
1. P&L / Income Statement (Revenue, COGS, OpEx, EBITDA, Depreciation, EBIT, Interest, Taxes, Net Profit)
2. Balance Sheet & Working Capital (AR via DSO, Inventory via DIO, AP via DPO, Net Working Capital, PPE, Debt)
3. Cash Flow Statement (CFO, CFI, CFF, Net Cash Flow, Ending Cash)

Explicitly separates:
- Operating Cash-Flow Break-Even (CFO > 0)
- Post-Investment/Debt Cash-Flow Break-Even (Net Cash Flow > 0)
- Accounting Break-Even (Net Profit > 0)
- Capital Needed to Prevent Negative Cash (Insolvency Deficit)
- Capital Needed to Maintain Minimum Reserve (Reserve Deficit)
Handles zero-revenue, negative cash, and break-even-not-reached cases without errors.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple

class StartupFinancialEngine:
    def __init__(
        self,
        initial_capital: float = 20.0,       # Initial capital at t=0 (₹ Lakhs)
        min_cash_reserve: float = 3.0,       # Required liquidity reserve buffer (₹ Lakhs)
        tax_rate: float = 0.22,              # Corporate tax rate (22%)
        annual_depr_rate: float = 0.15,      # Straight-line depreciation rate on setup PPE (15% p.a.)
        base_dso: float = 7.0,               # Days Sales Outstanding
        base_dio: float = 15.0,              # Days Inventory Outstanding
        base_dpo: float = 21.0               # Days Payable Outstanding
    ):
        self.initial_capital = float(initial_capital)
        self.min_cash_reserve = float(min_cash_reserve)
        self.tax_rate = float(tax_rate)
        self.annual_depr_rate = float(annual_depr_rate)
        self.base_dso = float(base_dso)
        self.base_dio = float(base_dio)
        self.base_dpo = float(base_dpo)

    def compute_debt_amortisation(self, principal: float, annual_rate: float, tenure_months: int) -> Dict[str, np.ndarray]:
        """
        Calculates monthly Equal Monthly Installment (EMI), interest, principal, and balance schedule.
        Convention: Monthly compounding with rate i = annual_rate / 12 / 100.
        """
        principal = float(principal)
        tenure_months = int(tenure_months)
        
        if principal <= 0.0 or tenure_months <= 0:
            return {
                "emi": np.zeros(max(1, tenure_months)),
                "interest": np.zeros(max(1, tenure_months)),
                "principal": np.zeros(max(1, tenure_months)),
                "balance": np.zeros(max(1, tenure_months))
            }

        r = (float(annual_rate) / 100.0) / 12.0
        if r > 0.0:
            emi = principal * (r * (1.0 + r)**tenure_months) / ((1.0 + r)**tenure_months - 1.0)
        else:
            emi = principal / tenure_months

        interest_sched = np.zeros(tenure_months)
        principal_sched = np.zeros(tenure_months)
        balance_sched = np.zeros(tenure_months)
        curr_bal = principal

        for m in range(tenure_months):
            intr = curr_bal * r
            prn = min(emi - intr, curr_bal)
            curr_bal = max(0.0, curr_bal - prn)
            
            # Clean up residual balance on final month
            if m == tenure_months - 1 and curr_bal < 1e-4:
                prn += curr_bal
                curr_bal = 0.0
                
            interest_sched[m] = intr
            principal_sched[m] = prn
            balance_sched[m] = curr_bal

        return {
            "emi": np.full(tenure_months, emi),
            "interest": interest_sched,
            "principal": principal_sched,
            "balance": balance_sched
        }

    def simulate_startup_trajectory(
        self,
        horizon_months: int = 12,
        revenue_trajectory: np.ndarray = None,       # Monthly gross revenue (₹ Lakhs)
        unit_sales_trajectory: np.ndarray = None,    # Monthly units sold
        unit_price: float = 350.0,                   # Selling price per unit (₹)
        cogs_ratio: float = 0.36,                    # Direct variable costs as fraction of revenue
        setup_costs: float = 8.0,                    # Upfront CapEx in Month 1 (₹ Lakhs)
        monthly_rent: float = 0.60,                  # Fixed monthly rent (₹ Lakhs)
        monthly_salaries: float = 0.90,              # Base monthly salaries (₹ Lakhs)
        monthly_utilities_other: float = 0.25,       # Utilities, software, insurance (₹ Lakhs)
        cac_per_customer: float = 120.0,             # Customer acquisition cost (₹)
        monthly_marketing_budget: float = 0.40,      # Baseline marketing budget (₹ Lakhs)
        launch_delay_months: int = 0,                # Pre-launch build phase (zero revenue)
        is_staged_hiring: bool = False,              # Phased recruitment toggle
        debt_principal: float = 0.0,                 # Total borrowed loan principal (₹ Lakhs)
        debt_interest_rate: float = 11.5,            # Borrowing rate (% p.a.)
        debt_tenure: int = 36,                       # Repayment tenure (months)
        dso_override: float = None,
        dio_override: float = None,
        dpo_override: float = None
    ) -> pd.DataFrame:
        """
        Executes full 3-statement financial simulation and calculates mathematically distinct
        break-even indicators, cash trough, and dual funding deficit metrics.
        """
        horizon_months = max(1, int(horizon_months))
        months = np.arange(1, horizon_months + 1)

        dso = float(dso_override if dso_override is not None else self.base_dso)
        dio = float(dio_override if dio_override is not None else self.base_dio)
        dpo = float(dpo_override if dpo_override is not None else self.base_dpo)

        # 1. Revenue Trajectory (₹ Lakhs)
        if revenue_trajectory is not None:
            rev = np.array(revenue_trajectory, dtype=float)[:horizon_months]
            if len(rev) < horizon_months:
                rev = np.pad(rev, (0, horizon_months - len(rev)), mode="edge")
        elif unit_sales_trajectory is not None:
            units = np.array(unit_sales_trajectory, dtype=float)[:horizon_months]
            if len(units) < horizon_months:
                units = np.pad(units, (0, horizon_months - len(units)), mode="edge")
            rev = (units * float(unit_price)) / 100000.0 # Convert ₹ to ₹ Lakhs
        else:
            # Default zero revenue if unprovided
            rev = np.zeros(horizon_months, dtype=float)

        # Apply pre-launch delay: zero revenue during build phase
        if launch_delay_months > 0:
            delay_idx = min(horizon_months, int(launch_delay_months))
            rev[:delay_idx] = 0.0

        # 2. Operating Expenses
        cogs = rev * float(cogs_ratio)
        rent = np.full(horizon_months, float(monthly_rent))
        other_opex = np.full(horizon_months, float(monthly_utilities_other))

        # Salaries: Full upfront vs. Staged
        salaries = np.full(horizon_months, float(monthly_salaries))
        if is_staged_hiring:
            for i in range(horizon_months):
                if i < 3:
                    salaries[i] = float(monthly_salaries) * 0.50
                elif i < 6:
                    salaries[i] = float(monthly_salaries) * 0.80
                else:
                    salaries[i] = float(monthly_salaries) * 1.05

        # Marketing: Fixed budget + variable CAC component
        marketing = np.full(horizon_months, float(monthly_marketing_budget))
        if unit_sales_trajectory is not None and float(unit_price) > 0:
            implied_units = (rev * 100000.0) / float(unit_price)
            var_mkt = (implied_units * (float(cac_per_customer) * 0.15)) / 100000.0
            marketing += np.clip(var_mkt, 0.0, 1.5)

        total_opex = salaries + rent + other_opex + marketing
        ebitda = rev - cogs - total_opex

        # 3. Capital Expenditures & Depreciation
        capex = np.zeros(horizon_months)
        capex[0] = float(setup_costs) # Upfront fitout / equipment in Month 1

        ppe = np.zeros(horizon_months)
        depreciation = np.zeros(horizon_months)
        curr_ppe = 0.0
        monthly_depr_rate = self.annual_depr_rate / 12.0

        # 4. Debt Schedule (Principal, Interest, EMI)
        debt_principal = float(debt_principal)
        debt_borrowed = np.zeros(horizon_months)
        debt_borrowed[0] = debt_principal

        total_interest_paid = np.zeros(horizon_months)
        total_principal_paid = np.zeros(horizon_months)
        total_debt_balance = np.zeros(horizon_months)

        if debt_principal > 0:
            sched = self.compute_debt_amortisation(debt_principal, debt_interest_rate, debt_tenure)
            use_len = min(horizon_months, len(sched["interest"]))
            total_interest_paid[:use_len] = sched["interest"][:use_len]
            total_principal_paid[:use_len] = sched["principal"][:use_len]
            total_debt_balance[:use_len] = sched["balance"][:use_len]

        # 5. Working Capital (AR, Inventory, AP, NWC)
        ar = rev * (dso / 30.0)
        inv = cogs * (dio / 30.0)
        ap = cogs * (dpo / 30.0)
        nwc = ar + inv - ap

        # 6. Monthly Financial Flow Loop
        ebt = np.zeros(horizon_months)
        tax = np.zeros(horizon_months)
        net_profit = np.zeros(horizon_months)
        cfo = np.zeros(horizon_months)
        cfi = np.zeros(horizon_months)
        cff = np.zeros(horizon_months)
        net_cash_flow = np.zeros(horizon_months)
        ending_cash = np.zeros(horizon_months)

        curr_cash = self.initial_capital
        prev_nwc = 0.0

        for i in range(horizon_months):
            # PPE
            curr_ppe += capex[i]
            depr = curr_ppe * monthly_depr_rate
            depreciation[i] = depr
            curr_ppe = max(0.0, curr_ppe - depr)
            ppe[i] = curr_ppe

            # P&L
            ebit = ebitda[i] - depr
            intr = total_interest_paid[i]
            curr_ebt = ebit - intr
            # Taxes applied only on positive EBT
            curr_tax = max(0.0, curr_ebt * self.tax_rate)
            curr_pat = curr_ebt - curr_tax

            ebt[i] = curr_ebt
            tax[i] = curr_tax
            net_profit[i] = curr_pat

            # Cash Flow Statement (Cash Conservation)
            delta_nwc = nwc[i] - (nwc[i-1] if i > 0 else prev_nwc)
            curr_cfo = ebitda[i] - curr_tax - delta_nwc
            curr_cfi = -capex[i]
            curr_cff = debt_borrowed[i] - total_principal_paid[i] - total_interest_paid[i]

            net_flow = curr_cfo + curr_cfi + curr_cff
            curr_cash += net_flow

            cfo[i] = curr_cfo
            cfi[i] = curr_cfi
            cff[i] = curr_cff
            net_cash_flow[i] = net_flow
            ending_cash[i] = curr_cash

        # 7. Mathematical Break-Even Determinations
        # (a) Operating Cash Flow Break-Even (Month when CFO > 0)
        cfo_be_idx = np.where(cfo > 0.0)[0]
        break_even_cfo_month = int(cfo_be_idx[0] + 1) if len(cfo_be_idx) > 0 else None

        # (b) Post-Investment/Debt Cash Flow Break-Even (Month when Net Cash Flow > 0)
        net_cf_be_idx = np.where(net_cash_flow > 0.0)[0]
        break_even_net_cf_month = int(net_cf_be_idx[0] + 1) if len(net_cf_be_idx) > 0 else None

        # (c) Accounting Break-Even (Month when Net Profit > 0)
        pnl_be_idx = np.where(net_profit > 0.0)[0]
        break_even_pnl_month = int(pnl_be_idx[0] + 1) if len(pnl_be_idx) > 0 else None

        # 8. Cash Trough and Dual Additional Funding Requirements
        min_cash_balance = float(np.min(ending_cash))
        min_cash_month = int(np.argmin(ending_cash)) + 1

        # Deficit 1: Capital needed to prevent outright insolvency (negative cash < 0)
        funding_needed_to_prevent_negative_cash = max(0.0, -min_cash_balance)

        # Deficit 2: Capital needed to maintain the required minimum safety reserve
        funding_needed_to_maintain_reserve = max(0.0, self.min_cash_reserve - min_cash_balance)

        # Liquidity Indicators
        is_reserve_breached = min_cash_balance < self.min_cash_reserve
        is_insolvent = min_cash_balance < 0.0
        cash_deficit_from_reserve = np.maximum(0.0, self.min_cash_reserve - ending_cash)
        cash_deficit_from_zero = np.maximum(0.0, -ending_cash)

        # Monthly Burn and Runway
        monthly_burn = np.maximum(0.05, np.abs(np.minimum(0.0, net_cash_flow)))
        runway_months = np.where(ending_cash > 0, ending_cash / monthly_burn, 0.0)
        runway_months = np.clip(runway_months, 0.0, 36.0)

        # Debt Service Coverage Ratio (DSCR): EBITDA / (Principal + Interest)
        debt_service = total_principal_paid + total_interest_paid
        dscr = np.where(debt_service > 0, ebitda / np.maximum(debt_service, 0.01), 99.0)
        dscr = np.clip(dscr, 0.0, 20.0)

        df_out = pd.DataFrame({
            "month": months,
            "revenue": np.round(rev, 2),
            "cogs": np.round(cogs, 2),
            "salaries": np.round(salaries, 2),
            "rent": np.round(rent, 2),
            "marketing": np.round(marketing, 2),
            "other_opex": np.round(other_opex, 2),
            "total_opex": np.round(total_opex, 2),
            "ebitda": np.round(ebitda, 2),
            "depreciation": np.round(depreciation, 2),
            "ebt": np.round(ebt, 2),
            "tax": np.round(tax, 2),
            "net_profit": np.round(net_profit, 2),
            "cfo": np.round(cfo, 2),
            "cfi": np.round(cfi, 2),
            "cff": np.round(cff, 2),
            "net_cash_flow": np.round(net_cash_flow, 2),
            "ending_cash": np.round(ending_cash, 2),
            "min_cash_reserve": self.min_cash_reserve,
            "cash_breach_reserve": is_reserve_breached,
            "cash_breach_zero": is_insolvent,
            "cash_deficit_reserve": np.round(cash_deficit_from_reserve, 2),
            "cash_deficit_zero": np.round(cash_deficit_from_zero, 2),
            "cash_runway_months": np.round(runway_months, 1),
            "working_capital_nwc": np.round(nwc, 2),
            "total_debt_balance": np.round(total_debt_balance, 2),
            "dscr": np.round(dscr, 2)
        })

        df_out.attrs = {
            "break_even_cfo_month": break_even_cfo_month,
            "break_even_net_cf_month": break_even_net_cf_month,
            "break_even_pnl_month": break_even_pnl_month,
            "min_ending_cash": round(min_cash_balance, 2),
            "min_cash_month": min_cash_month,
            "funding_needed_to_prevent_negative_cash": round(funding_needed_to_prevent_negative_cash, 2),
            "funding_needed_to_maintain_reserve": round(funding_needed_to_maintain_reserve, 2),
            "is_reserve_breached": bool(is_reserve_breached),
            "is_insolvent": bool(is_insolvent),
            "total_net_profit": round(float(np.sum(net_profit)), 2),
            "initial_capital": self.initial_capital,
            "min_cash_reserve": self.min_cash_reserve
        }

        return df_out


# Backward compatibility alias
CorporateFinancialEngine = StartupFinancialEngine
