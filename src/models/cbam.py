import torch
import torch.nn as nn


class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg = self.fc(self.avg_pool(x.unsqueeze(-1)).squeeze(-1))

        mx = self.fc(self.max_pool(x.unsqueeze(-1)).squeeze(-1))

        attention = self.sigmoid(avg + mx)

        return x * attention


class SpatialAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv1d(
            2,
            1,
            kernel_size=7,
            padding=3
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        x = x.unsqueeze(-1)

        avg = torch.mean(x, dim=1, keepdim=True)

        mx, _ = torch.max(x, dim=1, keepdim=True)

        attention = self.sigmoid(
            self.conv(
                torch.cat([avg, mx], dim=1)
            )
        )

        x = x * attention

        return x.squeeze(-1)


class CBAM(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.channel = ChannelAttention(channels)

        self.spatial = SpatialAttention()

    def forward(self, x):

        x = self.channel(x)

        x = self.spatial(x)

        return x