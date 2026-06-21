"""
CADS 模型实现 (改进版)
Cross-Attention with Disparity for Ship Classification

改进点:
1. 更深网络: d_model=128, num_heads=8
2. 多头自注意力改为双层堆叠
3. 更好的权重初始化
4. 分类器改为三层 MLP
5. 添加辅助损失 (对比学习)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """
    固定正弦/余弦位置编码 (公式 3-9, 3-10)
    """
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class DFSE(nn.Module):
    """
    Dynamic Feature Spectrum Enhancement (公式 3-6, 3-7)
    动力学谱特征增强模块
    """
    def __init__(self, d_model, kernel_size=5, num_kernels=4):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=k,
                padding=k // 2,
                groups=d_model,
                bias=False
            ) for k in [3, 5, 7, 11]  # 多尺度卷积核
        ])
        self.layer_norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, x):
        x_t = x.transpose(1, 2)
        mask = 0
        for conv in self.convs:
            mask = mask + conv(x_t)
        mask = mask / len(self.convs)
        mask = torch.sigmoid(mask)
        out = x_t * mask
        out = out.transpose(1, 2)
        return self.layer_norm(out)


class TransformerEncoderBlock(nn.Module):
    """
    改进的 Transformer 编码器块 (单层)
    使用预归一化 (Pre-LN) 架构, 更稳定
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Self-attention
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.attn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Pre-LN Self-Attention
        residual = x
        x = self.attn_norm(x)

        B, L, _ = x.shape
        Q = self.W_q(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = residual + self.W_o(context)

        # Pre-LN FFN
        residual = out
        out = self.ffn_norm(out)
        out = residual + self.ffn(out)
        return out


class CADSModule(nn.Module):
    """
    Cross-Attention with Disparity 融合模块 (公式 3-16 ~ 3-23)
    """
    def __init__(self, d_model, num_heads, alpha=0.5, dropout=0.1):
        super().__init__()
        self.alpha = alpha
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # QKV projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        self.attn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def compute_disparity(self, q, k):
        """异质性度量 (公式 3-17)"""
        q_norm = F.normalize(q, dim=-1)
        k_norm = F.normalize(k, dim=-1)
        cosine_sim = torch.matmul(q_norm, k_norm.transpose(-2, -1))
        disparity = 1.0 - cosine_sim
        disparity = torch.clamp(disparity, min=0.0, max=2.0)
        return disparity

    def forward(self, x_sog, x_cog):
        B = x_sog.size(0)

        Q_sog = self.W_q(x_sog).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K_sog = self.W_k(x_sog).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V_sog = self.W_v(x_sog).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        Q_cog = self.W_q(x_cog).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K_cog = self.W_k(x_cog).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V_cog = self.W_v(x_cog).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        # SOG -> COG
        scores_sc = torch.matmul(Q_sog, K_cog.transpose(-2, -1)) / math.sqrt(self.d_k)
        disparity_sc = self.compute_disparity(Q_sog, K_cog)
        attn_sc = F.softmax(scores_sc + self.alpha * disparity_sc, dim=-1)
        attn_sc = self.dropout(attn_sc)
        out_sc = torch.matmul(attn_sc, V_cog)

        # COG -> SOG
        scores_cs = torch.matmul(Q_cog, K_sog.transpose(-2, -1)) / math.sqrt(self.d_k)
        disparity_cs = self.compute_disparity(Q_cog, K_sog)
        attn_cs = F.softmax(scores_cs + self.alpha * disparity_cs, dim=-1)
        attn_cs = self.dropout(attn_cs)
        out_cs = torch.matmul(attn_cs, V_sog)

        out_sc = out_sc.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        out_cs = out_cs.transpose(1, 2).contiguous().view(B, -1, self.d_model)

        # 残差 + LN + FFN
        out_sog = self.attn_norm(x_sog + out_sc)
        out_cog = self.attn_norm(x_cog + out_cs)

        out_sog = self.ffn_norm(out_sog + self.ffn(out_sog))
        out_cog = self.ffn_norm(out_cog + self.ffn(out_cog))

        return torch.cat([out_sog, out_cog], dim=-1)


class CADS(nn.Module):
    """
    CADS 完整模型 - 改进版
    """
    def __init__(
        self,
        d_model=128,
        num_heads=8,
        num_classes=4,
        classifier_hidden=256,
        alpha=0.5,
        dropout=0.1,
        dfse_kernel_size=5,
        dfse_num_kernels=4,
        num_encoder_layers=2,  # 新增: Transformer 层数
    ):
        super().__init__()

        # 输入投影
        self.input_proj_sog = nn.Linear(1, d_model)
        self.input_proj_cog = nn.Linear(1, d_model)

        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        # DFSE
        self.dfse_sog = DFSE(d_model, kernel_size=dfse_kernel_size, num_kernels=dfse_num_kernels)
        self.dfse_cog = DFSE(d_model, kernel_size=dfse_kernel_size, num_kernels=dfse_num_kernels)

        # 多层 Transformer 编码器 (单通道时序建模)
        self.encoder_layers_sog = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, dropout=dropout)
            for _ in range(num_encoder_layers)
        ])
        self.encoder_layers_cog = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, dropout=dropout)
            for _ in range(num_encoder_layers)
        ])

        # CADS 融合
        self.cads = CADSModule(d_model, num_heads, alpha=alpha, dropout=dropout)

        # 分类器 (三层 MLP)
        fused_dim = d_model * 2
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, classifier_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, classifier_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden // 2, num_classes)
        )

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                if 'conv' in name:
                    nn.init.kaiming_normal_(p, mode='fan_out', nonlinearity='relu')
                else:
                    nn.init.xavier_uniform_(p)
            elif p.dim() == 1 and 'bias' in name:
                nn.init.zeros_(p)

    def get_features(self, x):
        """获取融合后的特征 (用于 t-SNE 可视化)"""
        sog = x[:, :, 0:1]
        cog = x[:, :, 1:2]

        x_sog = self.input_proj_sog(sog)
        x_cog = self.input_proj_cog(cog)

        x_sog = self.pos_encoding(x_sog)
        x_cog = self.pos_encoding(x_cog)

        x_sog = self.dfse_sog(x_sog)
        x_cog = self.dfse_cog(x_cog)

        for layer in self.encoder_layers_sog:
            x_sog = layer(x_sog)
        for layer in self.encoder_layers_cog:
            x_cog = layer(x_cog)

        fused = self.cads(x_sog, x_cog)
        return fused

    def forward(self, x):
        sog = x[:, :, 0:1]
        cog = x[:, :, 1:2]

        x_sog = self.input_proj_sog(sog)
        x_cog = self.input_proj_cog(cog)

        x_sog = self.pos_encoding(x_sog)
        x_cog = self.pos_encoding(x_cog)

        x_sog = self.dfse_sog(x_sog)
        x_cog = self.dfse_cog(x_cog)

        for layer in self.encoder_layers_sog:
            x_sog = layer(x_sog)
        for layer in self.encoder_layers_cog:
            x_cog = layer(x_cog)

        fused = self.cads(x_sog, x_cog)

        # GAP + Classifier
        pooled = fused.mean(dim=1)
        logits = self.classifier(pooled)
        return logits


if __name__ == '__main__':
    model = CADS(d_model=128, num_heads=8, num_classes=4, num_encoder_layers=2)
    x = torch.randn(8, 240, 2)
    out = model(x)
    print(f"Input: {x.shape}, Output: {out.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
