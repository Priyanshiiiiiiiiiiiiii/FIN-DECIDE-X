"""
FIN-DECIDE X: Temporal Convolutional Network (TCN)
Implements Dilated Causal 1D Convolutions with Residual Connections and Multi-Quantile Prediction Heads.
Serves as the deep learning architectural comparison against the LSTM.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List

class ChausalConv1d(nn.Module):
    """
    1D Causal Convolution ensuring output at time t only depends on inputs up to time t.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        # Remove padding from the future to enforce strict causality
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.conv1 = ChausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        
        self.conv2 = ChausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        
        self.net = nn.Sequential(
            self.conv1, self.relu1, self.drop1,
            self.conv2, self.relu2, self.drop2
        )
        
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x if self.downsample is None else self.downsample(x)
        out = self.net(x)
        return self.relu(out + res)


class QuantileTCN(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        num_channels: List[int] = [32, 32, 64], 
        kernel_size: int = 3, 
        dropout: float = 0.2
    ):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_ch = input_dim if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation=dilation_size, dropout=dropout))
            
        self.network = nn.Sequential(*layers)
        self.fc = nn.Sequential(
            nn.Linear(num_channels[-1], 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3) # p10, p50, p90
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, seq_len, input_dim]
        # Transpose for Conv1d: [batch_size, input_dim, seq_len]
        x_trans = x.transpose(1, 2)
        feat = self.network(x_trans)
        last_feat = feat[:, :, -1] # [batch_size, num_channels[-1]]
        
        raw_quantiles = self.fc(last_feat)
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
        self.eval()
        curr_seq = initial_seq.copy()
        p10_list, p50_list, p90_list = [], [], []
        
        with torch.no_grad():
            for h in range(horizon):
                inp = torch.tensor(curr_seq[np.newaxis, :, :], dtype=torch.float32)
                preds = self.forward(inp).numpy()[0]
                
                mean_y = scaler_y.mean_[target_idx]
                scale_y = scaler_y.scale_[target_idx]
                
                u_p10 = preds[0] * scale_y + mean_y
                u_p50 = preds[1] * scale_y + mean_y
                u_p90 = preds[2] * scale_y + mean_y
                
                p10_list.append(u_p10)
                p50_list.append(u_p50)
                p90_list.append(u_p90)
                
                new_row = curr_seq[-1].copy()
                new_row[target_idx] = preds[1]
                curr_seq = np.vstack([curr_seq[1:], new_row])
                
        return np.array(p10_list), np.array(p50_list), np.array(p90_list)
