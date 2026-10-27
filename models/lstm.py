"""
FIN-DECIDE X: Deep Learning LSTM with Multi-Quantile Probabilistic Forecasting
Implements an LSTM network predicting 10th, 50th (median), and 90th percentiles using Pinball Loss.
Guarantees non-crossing quantiles and outputs calibrated prediction intervals.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List

class PinballLoss(nn.Module):
    """
    Pinball (Quantile) loss for multi-quantile regression:
    Loss_q(y, y_hat) = max(q * (y - y_hat), (1 - q) * (y_hat - y))
    """
    def __init__(self, quantiles: List[float] = [0.10, 0.50, 0.90]):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # preds: [batch_size, num_quantiles]
        # target: [batch_size, 1] or [batch_size]
        if target.ndim == 1:
            target = target.unsqueeze(-1)
        
        losses = []
        for i, q in enumerate(self.quantiles):
            error = target - preds[:, i:i+1]
            loss_q = torch.max(q * error, (q - 1.0) * error)
            losses.append(loss_q)
            
        total_loss = torch.mean(torch.cat(losses, dim=-1))
        
        # Quantile crossing penalty (ensure p10 <= p50 <= p90)
        p10 = preds[:, 0:1]
        p50 = preds[:, 1:2]
        p90 = preds[:, 2:3]
        crossing_penalty = torch.mean(torch.relu(p10 - p50) + torch.relu(p50 - p90)) * 5.0
        
        return total_loss + crossing_penalty


class QuantileLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3)  # Outputs [p10, p50, p90]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, seq_len, input_dim]
        out, _ = self.lstm(x)
        # Use last hidden state
        last_out = out[:, -1, :]
        raw_quantiles = self.fc(last_out)
        
        # Enforce non-decreasing order: p10, p50 = p10 + softplus(delta1), p90 = p50 + softplus(delta2)
        base = raw_quantiles[:, 0:1]
        delta1 = torch.nn.functional.softplus(raw_quantiles[:, 1:2])
        delta2 = torch.nn.functional.softplus(raw_quantiles[:, 2:3])
        
        p10 = base
        p50 = base + delta1
        p90 = p50 + delta2
        
        return torch.cat([p10, p50, p90], dim=-1)

    def predict_autoregressive(
        self, 
        initial_seq: np.ndarray, 
        horizon: int, 
        scaler_X, 
        scaler_y, 
        target_idx: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Rolls forward the LSTM autoregressively for `horizon` months.
        Returns unscaled (p10, p50, p90) arrays of shape [horizon].
        """
        self.eval()
        curr_seq = initial_seq.copy() # shape [seq_len, num_features]
        
        p10_list, p50_list, p90_list = [], [], []
        
        with torch.no_grad():
            for h in range(horizon):
                inp = torch.tensor(curr_seq[np.newaxis, :, :], dtype=torch.float32)
                preds = self.forward(inp).numpy()[0] # [p10, p50, p90] scaled
                
                # Unscale each quantile
                # scaler_y was fit on shape [N, 1]
                mean_y = scaler_y.mean_[target_idx]
                scale_y = scaler_y.scale_[target_idx]
                
                u_p10 = preds[0] * scale_y + mean_y
                u_p50 = preds[1] * scale_y + mean_y
                u_p90 = preds[2] * scale_y + mean_y
                
                p10_list.append(u_p10)
                p50_list.append(u_p50)
                p90_list.append(u_p90)
                
                # Update next step in sequence using p50 as central rollout
                new_row = curr_seq[-1].copy()
                new_row[target_idx] = preds[1]
                curr_seq = np.vstack([curr_seq[1:], new_row])
                
        return np.array(p10_list), np.array(p50_list), np.array(p90_list)
