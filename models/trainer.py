"""
FIN-DECIDE X: Model Training & Evaluation Engine
Performs chronological training, validation early stopping, and testing for LSTM, TCN, and Baselines.
Saves checkpoints and scalers with zero data leakage.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import pickle
from typing import Dict, Any, Tuple

from data.generator import FinancialDataGenerator, ChronologicalDataSplitter
from models.lstm import QuantileLSTM, PinballLoss
from models.tcn import QuantileTCN
from models.baseline import SeasonalNaiveBaseline, StatisticalHoltWintersBaseline, evaluate_forecast

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class ModelTrainer:
    def __init__(self, data_path: str = None, seq_len: int = 12):
        self.seq_len = seq_len
        if data_path is None:
            data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "monthly_financials.csv")
        self.data_path = data_path
        self.df = pd.read_csv(data_path)
        
        self.feature_cols = [
            "revenue", "cogs", "opex", "collections", 
            "dso_days", "interest_rate", "inflation_rate"
        ]
        self.target_cols = ["revenue"]
        
        self.splitter = ChronologicalDataSplitter(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
        self.splits = self.splitter.split_and_scale(
            self.df, self.feature_cols, self.target_cols, seq_length=self.seq_len, horizon=1
        )

    def train_lstm(self, epochs: int = 150, lr: float = 0.005, batch_size: int = 16) -> Tuple[QuantileLSTM, Dict[str, Any]]:
        X_tr = torch.tensor(self.splits["X_train"], dtype=torch.float32)
        y_tr = torch.tensor(self.splits["y_train"], dtype=torch.float32)
        X_va = torch.tensor(self.splits["X_val"], dtype=torch.float32)
        y_va = torch.tensor(self.splits["y_val"], dtype=torch.float32)

        dataset = TensorDataset(X_tr, y_tr)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        input_dim = len(self.feature_cols)
        model = QuantileLSTM(input_dim=input_dim, hidden_dim=64, num_layers=2, dropout=0.2)
        criterion = PinballLoss(quantiles=[0.10, 0.50, 0.90])
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=15)

        best_val_loss = float("inf")
        best_state = None
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                preds = model(batch_X)
                loss = criterion(preds, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(batch_X)
            epoch_loss /= len(dataset)

            # Validation
            model.eval()
            with torch.no_grad():
                val_preds = model(X_va)
                val_loss = criterion(val_preds, y_va).item()

            scheduler.step(val_loss)
            history["train_loss"].append(round(epoch_loss, 4))
            history["val_loss"].append(round(val_loss, 4))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict()

        if best_state is not None:
            model.load_state_dict(best_state)

        # Save model
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "lstm_model.pt"))
        return model, history

    def train_tcn(self, epochs: int = 150, lr: float = 0.005, batch_size: int = 16) -> Tuple[QuantileTCN, Dict[str, Any]]:
        X_tr = torch.tensor(self.splits["X_train"], dtype=torch.float32)
        y_tr = torch.tensor(self.splits["y_train"], dtype=torch.float32)
        X_va = torch.tensor(self.splits["X_val"], dtype=torch.float32)
        y_va = torch.tensor(self.splits["y_val"], dtype=torch.float32)

        dataset = TensorDataset(X_tr, y_tr)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        input_dim = len(self.feature_cols)
        model = QuantileTCN(input_dim=input_dim, num_channels=[32, 32, 64], kernel_size=3, dropout=0.2)
        criterion = PinballLoss(quantiles=[0.10, 0.50, 0.90])
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=15)

        best_val_loss = float("inf")
        best_state = None
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                preds = model(batch_X)
                loss = criterion(preds, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(batch_X)
            epoch_loss /= len(dataset)

            # Validation
            model.eval()
            with torch.no_grad():
                val_preds = model(X_va)
                val_loss = criterion(val_preds, y_va).item()

            scheduler.step(val_loss)
            history["train_loss"].append(round(epoch_loss, 4))
            history["val_loss"].append(round(val_loss, 4))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict()

        if best_state is not None:
            model.load_state_dict(best_state)

        # Save model
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "tcn_model.pt"))
        return model, history

    def train_and_evaluate_all(self, horizon: int = 18) -> Dict[str, Any]:
        """
        Trains LSTM, TCN, and fits Baselines on Train split.
        Evaluates on Chronological Test Split.
        """
        train_rev = self.splits["train_df"]["revenue"].values
        test_rev = self.splits["test_df"]["revenue"].values[:horizon]
        actual_horizon = len(test_rev)

        # 1. Seasonal-Naive Baseline
        s_naive = SeasonalNaiveBaseline(season_length=12)
        s_naive.fit(train_rev)
        sn_p10, sn_p50, sn_p90 = s_naive.predict(horizon=actual_horizon)
        sn_metrics = evaluate_forecast(test_rev, sn_p50, sn_p10, sn_p90)

        # 2. Holt-Winters Statistical Baseline
        hw = StatisticalHoltWintersBaseline(seasonal_periods=12)
        hw.fit(train_rev)
        hw_p10, hw_p50, hw_p90 = hw.predict(horizon=actual_horizon)
        hw_metrics = evaluate_forecast(test_rev, hw_p50, hw_p10, hw_p90)

        # 3. Quantile LSTM
        print("Training Quantile LSTM...")
        lstm_model, lstm_hist = self.train_lstm(epochs=120)
        # Prepare autoregressive rollout starting from end of validation set
        val_scaled_X = self.splits["scaler_X"].transform(self.splits["val_df"][self.feature_cols].values)
        init_seq = val_scaled_X[-self.seq_len:]
        lstm_p10, lstm_p50, lstm_p90 = lstm_model.predict_autoregressive(
            init_seq, horizon=actual_horizon, scaler_X=self.splits["scaler_X"], scaler_y=self.splits["scaler_y"]
        )
        lstm_metrics = evaluate_forecast(test_rev, lstm_p50, lstm_p10, lstm_p90)

        # 4. Quantile TCN
        print("Training Quantile TCN...")
        tcn_model, tcn_hist = self.train_tcn(epochs=120)
        tcn_p10, tcn_p50, tcn_p90 = tcn_model.predict_autoregressive(
            init_seq, horizon=actual_horizon, scaler_X=self.splits["scaler_X"], scaler_y=self.splits["scaler_y"]
        )
        tcn_metrics = evaluate_forecast(test_rev, tcn_p50, tcn_p10, tcn_p90)

        # Save metadata and scalers
        with open(os.path.join(CHECKPOINT_DIR, "scalers.pkl"), "wb") as f:
            pickle.dump({
                "scaler_X": self.splits["scaler_X"],
                "scaler_y": self.splits["scaler_y"],
                "feature_cols": self.feature_cols,
                "target_cols": self.target_cols,
                "seq_len": self.seq_len
            }, f)

        comparison_results = {
            "metrics": {
                "Seasonal_Naive": sn_metrics,
                "Holt_Winters_Statistical": hw_metrics,
                "Quantile_LSTM": lstm_metrics,
                "Quantile_TCN": tcn_metrics
            },
            "forecasts": {
                "actual": [round(float(x), 2) for x in test_rev],
                "Seasonal_Naive": {
                    "p10": [round(float(x), 2) for x in sn_p10],
                    "p50": [round(float(x), 2) for x in sn_p50],
                    "p90": [round(float(x), 2) for x in sn_p90]
                },
                "Holt_Winters": {
                    "p10": [round(float(x), 2) for x in hw_p10],
                    "p50": [round(float(x), 2) for x in hw_p50],
                    "p90": [round(float(x), 2) for x in hw_p90]
                },
                "Quantile_LSTM": {
                    "p10": [round(float(x), 2) for x in lstm_p10],
                    "p50": [round(float(x), 2) for x in lstm_p50],
                    "p90": [round(float(x), 2) for x in lstm_p90]
                },
                "Quantile_TCN": {
                    "p10": [round(float(x), 2) for x in tcn_p10],
                    "p50": [round(float(x), 2) for x in tcn_p50],
                    "p90": [round(float(x), 2) for x in tcn_p90]
                }
            }
        }
        return comparison_results

if __name__ == "__main__":
    trainer = ModelTrainer()
    results = trainer.train_and_evaluate_all()
    print("\n--- MODEL EXPERIMENTAL COMPARISON RESULTS ---")
    for model_name, metrics in results["metrics"].items():
        print(f"{model_name:25s}: {metrics}")
