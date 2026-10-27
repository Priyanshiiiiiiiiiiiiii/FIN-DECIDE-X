"""
FIN-DECIDE X: Data Layer
Generates realistic monthly corporate financial time series for a mid-tier manufacturing enterprise.
Includes revenue, COGS, OpEx, customer collections, working capital, and macroeconomic indicators.
Supports strict chronological train/val/test partitioning without data leakage.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler
import os

class FinancialDataGenerator:
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)

    def generate_monthly_series(self, n_months: int = 120, start_date: str = "2014-01-01") -> pd.DataFrame:
        """
        Generates n_months of monthly financial records for a manufacturing enterprise.
        Financial figures are in INR Lakhs (₹ Lakhs = 100,000 INR).
        """
        np.random.seed(self.seed)
        date_range = pd.date_range(start=start_date, periods=n_months, freq="MS")
        t = np.arange(n_months)

        # Macroeconomic drivers
        # Inflation cycle: 4.5% to 7.5%
        inflation = 5.5 + 1.2 * np.sin(2 * np.pi * t / 48) + 0.3 * np.random.randn(n_months)
        inflation = np.clip(inflation, 3.5, 9.0)

        # Interest rate cycle: 5.5% to 8.5%
        interest_rate = 6.2 + 0.8 * np.sin(2 * np.pi * (t - 6) / 48) + 0.2 * np.random.randn(n_months)
        interest_rate = np.clip(interest_rate, 4.5, 9.5)

        # Underlying Business Trend: Base ₹20L/month growing ~7% p.a.
        annual_growth = 0.07 / 12
        trend = 22.0 * np.exp(annual_growth * t)

        # Quarterly & Diwali/Fiscal Year seasonality
        # Indian fiscal year ends in March (month 3) -> strong push; Diwali Q3 push
        month_of_year = (t % 12) + 1
        seasonal_factors = {
            1: 0.96,  # Jan
            2: 0.98,  # Feb
            3: 1.18,  # Mar: Fiscal year-end sales rush
            4: 0.88,  # Apr: Post-fiscal pause
            5: 0.92,  # May
            6: 0.95,  # Jun
            7: 0.97,  # Jul: Monsoon start
            8: 0.99,  # Aug
            9: 1.05,  # Sep: Festive restocking
            10: 1.14, # Oct: Festive Diwali season
            11: 1.08, # Nov
            12: 1.02  # Dec
        }
        seasonality = np.array([seasonal_factors[m] for m in month_of_year])

        # Business cycle & random economic shocks
        cycle = 1.0 + 0.06 * np.sin(2 * np.pi * t / 36)
        shock = np.random.normal(0, 0.04, n_months)
        
        # Add a realistic external shock at Month 74 (e.g. supply chain crisis / COVID slowdown)
        shock_series = np.zeros(n_months)
        if n_months > 78:
            shock_series[74:78] = -0.22  # 22% sharp contraction for 4 months
            shock_series[78:84] = -0.08  # gradual recovery

        # 1. Revenue (in ₹ Lakhs)
        revenue = trend * seasonality * cycle * (1 + shock + shock_series)
        revenue = np.maximum(revenue, 8.0)

        # 2. Cost of Goods Sold (COGS)
        # Typically 56% to 62% of revenue, sensitive to inflation and raw material shocks
        cogs_ratio = 0.58 + 0.015 * (inflation - 5.5) / 2.0 + np.random.normal(0, 0.015, n_months)
        cogs_ratio = np.clip(cogs_ratio, 0.52, 0.68)
        cogs = revenue * cogs_ratio

        # 3. Operating Expenses (OpEx): Semi-fixed (Salaries, rent, utilities, administration)
        # Base ₹4.5L with inflation compounding + 7% variable operational costs
        base_opex = 4.8 * np.exp((annual_growth * 0.7) * t)
        variable_opex = 0.08 * revenue
        opex_noise = np.random.normal(0, 0.25, n_months)
        opex = base_opex + variable_opex + opex_noise
        opex = np.maximum(opex, 3.5)

        # 4. Working Capital Dynamics: Days Sales Outstanding (DSO) & Customer Collections
        # Standard DSO is ~50 days. In stress periods, DSO stretches to 70-80 days.
        base_dso = 52.0 + 8.0 * (interest_rate - 6.0) / 2.0 + np.random.normal(0, 3.0, n_months)
        if n_months > 78:
            base_dso[74:80] += 18.0  # payment delays during supply shock
        dso = np.clip(base_dso, 35.0, 85.0)

        # Customer cash collections:
        # Month t collections reflect revenue from Month t (fraction paid immediately/cash),
        # Month t-1, and Month t-2 depending on DSO.
        collections = np.zeros(n_months)
        # Initial burn-in collection
        for i in range(n_months):
            p_curr = np.clip(1.0 - (dso[i] / 60.0) * 0.7, 0.15, 0.45)
            p_prev = np.clip(0.55 * (dso[i] / 60.0), 0.35, 0.60)
            p_lag2 = np.clip(1.0 - p_curr - p_prev, 0.05, 0.25)
            
            rev_curr = revenue[i]
            rev_lag1 = revenue[i-1] if i >= 1 else revenue[0] * 0.98
            rev_lag2 = revenue[i-2] if i >= 2 else revenue[0] * 0.96
            
            # 1.5% average bad-debt / credit dispute write-off
            collections[i] = (rev_curr * p_curr + rev_lag1 * p_prev + rev_lag2 * p_lag2) * 0.985

        # 5. Accounts Receivable (AR) & Inventory
        # AR = Revenue * (DSO / 30)
        ar = revenue * (dso / 30.0)
        
        # Days Inventory Outstanding (DIO ~ 45 days)
        dio = 45.0 + np.random.normal(0, 2.5, n_months)
        inventory = cogs * (dio / 30.0)

        # Days Payable Outstanding (DPO ~ 40 days)
        dpo = 40.0 + np.random.normal(0, 2.0, n_months)
        ap = cogs * (dpo / 30.0)

        # Working Capital Gap = AR + Inventory - AP
        working_capital = ar + inventory - ap

        # 6. Operating Cash Flow (OCF)
        # OCF ≈ Collections - Cash COGS paid - Cash OpEx paid
        # Suppliers paid based on DPO lag
        cogs_cash_paid = np.zeros(n_months)
        for i in range(n_months):
            c_prev = cogs[i-1] if i >= 1 else cogs[0]
            cogs_cash_paid[i] = 0.5 * cogs[i] + 0.5 * c_prev
        
        operating_cash_flow = collections - cogs_cash_paid - opex

        df = pd.DataFrame({
            "date": date_range,
            "month_idx": t,
            "revenue": np.round(revenue, 2),
            "cogs": np.round(cogs, 2),
            "opex": np.round(opex, 2),
            "collections": np.round(collections, 2),
            "operating_cash_flow": np.round(operating_cash_flow, 2),
            "dso_days": np.round(dso, 1),
            "working_capital": np.round(working_capital, 2),
            "interest_rate": np.round(interest_rate, 2),
            "inflation_rate": np.round(inflation, 2)
        })
        return df


class ChronologicalDataSplitter:
    """
    Guarantees strict chronological train, validation, and test splits with zero data leakage.
    Scalers are strictly fitted on the train split only.
    """
    def __init__(self, train_ratio: float = 0.70, val_ratio: float = 0.15, test_ratio: float = 0.15):
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.feature_cols = []
        self.target_cols = []

    def split_and_scale(
        self, 
        df: pd.DataFrame, 
        feature_cols: list, 
        target_cols: list, 
        seq_length: int = 12, 
        horizon: int = 1
    ) -> Dict[str, Any]:
        self.feature_cols = feature_cols
        self.target_cols = target_cols
        
        n = len(df)
        n_train = int(n * self.train_ratio)
        n_val = int(n * (self.train_ratio + self.val_ratio))

        train_df = df.iloc[:n_train].copy()
        val_df = df.iloc[n_train:n_val].copy()
        test_df = df.iloc[n_val:].copy()

        # Fit scalers STRICTLY on training set
        X_train_raw = train_df[feature_cols].values
        y_train_raw = train_df[target_cols].values
        
        self.scaler_X.fit(X_train_raw)
        self.scaler_y.fit(y_train_raw)

        # Scale all splits using train-fitted scalers
        X_train_scaled = self.scaler_X.transform(X_train_raw)
        y_train_scaled = self.scaler_y.transform(y_train_raw)

        X_val_scaled = self.scaler_X.transform(val_df[feature_cols].values)
        y_val_scaled = self.scaler_y.transform(val_df[target_cols].values)

        X_test_scaled = self.scaler_X.transform(test_df[feature_cols].values)
        y_test_scaled = self.scaler_y.transform(test_df[target_cols].values)

        # Create sequential sliding windows (seq_length -> horizon)
        X_tr, y_tr = self._create_windows(X_train_scaled, y_train_scaled, seq_length, horizon)
        X_va, y_va = self._create_windows(X_val_scaled, y_val_scaled, seq_length, horizon)
        X_te, y_te = self._create_windows(X_test_scaled, y_test_scaled, seq_length, horizon)

        return {
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "X_train": X_tr, "y_train": y_tr,
            "X_val": X_va, "y_val": y_va,
            "X_test": X_te, "y_test": y_te,
            "scaler_X": self.scaler_X,
            "scaler_y": self.scaler_y,
            "feature_cols": feature_cols,
            "target_cols": target_cols
        }

    def _create_windows(self, X: np.ndarray, y: np.ndarray, seq_len: int, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
        X_list, y_list = [], []
        for i in range(len(X) - seq_len - horizon + 1):
            X_list.append(X[i : i + seq_len])
            y_list.append(y[i + seq_len : i + seq_len + horizon, 0]) # primary target (e.g. revenue or OCF)
        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


if __name__ == "__main__":
    generator = FinancialDataGenerator()
    df = generator.generate_monthly_series(n_months=120)
    data_dir = os.path.dirname(__file__)
    csv_path = os.path.join(data_dir, "monthly_financials.csv")
    df.to_csv(csv_path, index=False)
    print(f"Generated {len(df)} monthly financial records saved to {csv_path}")
    print(df.head())
