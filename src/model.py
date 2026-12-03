import torch
from torch import nn


class CausalConv1d(nn.Module):
    """因果卷积，裁去右侧填充以保持序列长度。"""

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(CausalConv1d, self).__init__()
        # 填充 (kernel_size - 1) * dilation 长度在序列最左侧
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            dilation=dilation,
        )

    def forward(self, x):
        # x shape: (Batch, Channels, Length)
        x = self.conv(x)
        # 截掉右侧多余的 padding 部分，保证输出长度与输入相同
        if self.padding != 0:
            x = x[:, :, : -self.padding]
        return x


class TCN_Baseline(nn.Module):
    def __init__(self, input_dim=51, hidden_dim=64, output_dim=1):
        super(TCN_Baseline, self).__init__()
        self.conv1 = CausalConv1d(input_dim, hidden_dim, kernel_size=3, dilation=1)
        self.conv2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2)
        self.gelu = nn.GELU()
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, output_dim)
        )

    def forward(self, x_time, router_features=None, **kwargs):
        x = x_time.transpose(1, 2)
        x = self.gelu(self.conv1(x))
        x = self.gelu(self.conv2(x))
        last_state = x[:, :, -1]  # 取最后时间步的特征用于质量预测
        return self.regressor(last_state)
