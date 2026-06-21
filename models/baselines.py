"""
对比基线模型
1. XGBoostClassifier
2. 1D-CNN
3. LSTM
4. Standard Transformer
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1D(nn.Module):
    """一维卷积神经网络基线"""
    def __init__(self, seq_len=240, input_dim=2, hidden_dim=64, num_classes=4):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim) -> (batch, input_dim, seq_len)
        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class LSTMClassifier(nn.Module):
    """LSTM 基线"""
    def __init__(self, input_dim=2, hidden_dim=128, num_layers=2, num_classes=4, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        # 取最后时间步输出
        out = out[:, -1, :]
        return self.fc(out)


class StandardTransformer(nn.Module):
    """
    标准 Transformer 基线
    将 SOG 和 COG 早期融合 (Early Fusion) 后送入 Transformer
    """
    def __init__(self, input_dim=2, d_model=64, num_heads=4, num_layers=2, num_classes=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(d_model // 2, num_classes)
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)  # Global Average Pooling
        return self.fc(x)
