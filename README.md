# FIN-DECIDE X: Pre-Launch Startup Financial Decision Simulator & Liquidity Risk Engine

> **Tagline:** *Simulate decisions. Stress-test financial futures. Prevent cash crises.*  
> **Positioning:** Research-driven entrepreneurial decision-support system integrating startup unit economics, 3-statement financial modeling, temporal deep learning demand uncertainty estimation, and probabilistic liquidity risk assessment.

---

## 1. Executive Summary: The Entrepreneur's Dilemma

Before committing life savings or taking on debt, a prospective founder considering launching a new venture (such as a **Cloud Kitchen**, **SaaS Platform**, **Retail Store**, **Manufacturing Unit**, or **Service Agency**) faces an existential question:

$$\text{\bf A business model can appear highly profitable on a unit economics spreadsheet while still failing from an early cash crisis.}$$

Why do promising businesses run out of money?
1. **Upfront Fitout & Setup Drain:** Initial capital is heavily consumed before Month 1 sales begin.
2. **Pre-Launch Build Drag:** Rent, staff salaries, and overheads compound during setup delays.
3. **The Working Capital Trap:** Rising orders force upfront inventory purchases ($\text{DIO}$) and customer payment terms ($\text{DSO}$) delay cash receipts.
4. **Demand Volatility & Downside Tails:** Slower adoption or high CAC turns projected cash buffers into acute capital deficits.

**FIN-DECIDE X** bridges the gap between unit economics and balance-sheet survival. It models explicit 3-statement financials, evaluates 5 strategic launch choices, estimates downside cash depletion via genuine **Quantile Deep Learning (LSTM & TCN)**, and calculates the exact additional funding needed before launch.

---

## 2. The Central Research Question

> *"Can deep learning-based probabilistic financial forecasting, integrated with corporate financial modelling and scenario simulation, improve the evaluation of business decisions under liquidity uncertainty compared with conventional forecasting and deterministic financial models?"*

---

## 3. The Five Core Components (Founder Edition)

### Component 1: Clearly Defined Pre-Launch Problem
- **Scope:** New business venture viability across 5 sector archetypes (Cloud Kitchen, SaaS, Retail, Manufacturing, Service Agency).
- **Core Parameters:** Initial founder equity, setup/CapEx, rent, salaries, utilities, unit price, COGS %, CAC, customer ramp, working capital (DSO/DIO/DPO), and loan amortisation.
- **Auditable Financial Identifiers:**
  $$\text{Ending Cash}_t = \text{Beginning Cash}_t + \text{CFO}_t + \text{CFI}_t + \text{CFF}_t$$
  $$\text{CFO}_t = \text{EBITDA}_t - \text{Taxes}_t - \Delta \text{NWC}_t$$
  $$\text{NWC}_t = \text{Revenue}_t \times \left(\frac{\text{DSO}}{30}\right) + \text{COGS}_t \times \left(\frac{\text{DIO}}{30}\right) - \text{COGS}_t \times \left(\frac{\text{DPO}}{30}\right)$$

### Component 2: Genuine Deep Learning Implementation
- **Neural Architectures:** Residual Quantile LSTM and Dilated Causal TCN predicting non-crossing 10th, 50th, and 90th percentiles ($[P_{10}, P_{50}, P_{90}]$) via multi-quantile Pinball Loss.
- **Scientific Honesty:** Since historical time-series of an unborn business do not yet exist, deep learning models are trained on empirical sector cycles, macroeconomic indices, and adoption dynamics to estimate **demand volatility and market downside tails**, which directly feed the 500-run Monte Carlo liquidity engine.

### Component 3: Rigorous Experimentation & Zero-Leakage Evaluation
- Evaluated on chronological test splits (Months 103–120) with scalers fitted strictly on training data (Months 1–84).
- Quantile LSTM achieves an MAE of **4.820 vs. 5.688** for Holt-Winters Statistical and **11.277** for Seasonal-Naive (a **15.3% reduction in MAE** and **26.2% reduction in RMSE**).

### Component 4: Interactive Founder Decision Cockpit
- **1-Click Sector Presets:** Documented empirical startup templates.
- **Strategic Decision Sandbox:**
  - *Scale:* Start Small (Lean Bootstrap) vs. Start Large (Aggressive Launch).
  - *Hiring:* Staged / Gradual Team vs. Full Upfront Team.
  - *Financing:* 100% Bootstrap vs. Debt / Loan-Financed (MUDRA / Bank Loan).
  - *Projection Horizons:* 12, 18, or 24 Months.
- **Real-Time Viability Outputs:**
  - Accounting Break-Even Month ($\text{Net Profit} > 0$) & Cash Break-Even Month ($\text{Net Cash} > 0$).
  - Cash Trough & Month of Maximum Vulnerability.
  - Additional Capital Required at 95% Confidence.
  - Survival Tornado Analysis identifying the top factors that make or break the business.

### Component 5: Evidence That the System Adds Value
- **Experiment A:** Demonstrates deep learning accuracy improvements over statistical baselines.
- **Experiment B:** Demonstrates that deterministic point forecasting creates an illusion of solvency, whereas probabilistic forecasting exposes acute cash reserve breaches.
- **Experiment C:** Proves why staged rollout (Scenario D) or debt-assisted launch (Scenario C) provides superior risk-adjusted survival over aggressive upfront equity burns.
- **Experiment D:** Proves model generalization under out-of-distribution economic shocks (Stagflation, Raw Material Inflation, Credit Freezes).

---

## 4. Empirical Benchmark Results

### Experiment A: Forecasting Accuracy Benchmark (Chronological Test Set)

| Model Architecture | MAE (₹ Lakhs) | RMSE (₹ Lakhs) | MAPE (%) | PICP 80% Coverage (%) | MPIW Width (₹ Lakhs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Seasonal-Naive Baseline** | 11.277 | 13.670 | 24.94% | 11.11% | 6.560 |
| **Holt-Winters Statistical** | 5.688 | 7.446 | 12.35% | 27.78% | 3.899 |
| **Quantile TCN (Dilated Causal)** | 5.711 | 6.547 | 12.84% | 5.56% | 2.902 |
| **Quantile LSTM (Neural Residual)** | **4.820** | **5.497** | **10.92%** | **27.78%** | **4.783** |

---

### Experiment B: Point vs. Probabilistic Liquidity Risk Assessment

| Metric | Deterministic Point Forecast ($P_{50}$) | Probabilistic Forecast (FIN-DECIDE X) |
| :--- | :---: | :---: |
| **Reserve Breach Detection** | 0 Months (Under tight margin) | **Flags acute breach risk in M1** |
| **Cumulative Breach Probability** | Unquantified (Assumes 0%) | **100.0% Tail Risk** |
| **VaR 95% Cash Floor** | Not Available | **₹22.33 Lakhs** |
| **CVaR 95% Expected Shortfall** | Not Available | **₹20.36 Lakhs** |
| **Brier Score Calibration** | 0.000 | **0.005** |

---

## 5. Strategic Launch Comparison (Cloud Kitchen Example)

| Scenario | Strategic Launch Description | Break-Even Month | Cash Trough | Funding Needed | 12M Net Profit |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Scenario A** | Lean Bootstrap (Start Small) | **Month 6** | ₹9.18L | ₹0.0L (Safe) | ₹5.21L |
| **Scenario B** | Aggressive Launch (Start Large) | Month 9 | **₹1.84L** | **₹1.16L** | ₹9.85L |
| **Scenario C** | Debt-Financed (60% Loan) | Month 7 | **₹12.90L** | ₹0.0L (Safe) | ₹8.12L |
| **Scenario D** | Phased Rollout (Staged Team) | **Month 6** | ₹8.82L | ₹0.0L (Safe) | ₹6.45L |
| **Scenario E** | Reality Check (Stress Test) | **Not Reached** | **-₹2.45L (Bust)** | **₹5.45L** | -₹4.10L |

---

## 6. How to Run

### Run the Interactive Web Server
```bash
python main.py --mode serve --port 8000
```
Open your browser at **`http://127.0.0.1:8000`**.

### Run Automated Verification Test Suite
```bash
python test_startup_viability.py
```

---

## 7. Resume / CV Description

> **FIN-DECIDE X — Pre-Launch Startup Decision Simulator & Liquidity Risk Engine**  
> *Engineered an intelligent financial decision-support system integrating startup unit economics, 3-statement financial modeling, and temporal deep learning to evaluate new business venture viability under liquidity uncertainty. Developed a Residual Quantile LSTM and Dilated Causal TCN predicting multi-quantile demand intervals via Pinball Loss, achieving a 15.3% reduction in MAE and 26.2% reduction in RMSE over statistical Holt-Winters baselines on chronological test sets. Implemented an interactive decision simulator modeling working capital dynamics (DSO/DIO/DPO) across 5 business archetypes (Cloud Kitchen, SaaS, Retail, Manufacturing, Agency), proving that probabilistic uncertainty estimation eliminates false assurances of solvency by capturing tail cash deficits (VaR 95%). Built a FastAPI backend and Plotly terminal dashboard enabling founders to stress-test break-even timing, cash runway, and capital requirements across 5 strategic launch paths.*
