import torch
import torch.nn as nn
import torch.nn.functional as F


# ===============================
# 3D Bottleneck Convolution
# ===============================
class BottConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels, k_size, bias=True, padding=1):
        super(BottConv, self).__init__()

        # 防止 in_channels // 8 变成 0
        mid_channels = max(1, mid_channels)

        # pointwise conv1
        self.pointwise1 = nn.Conv3d(in_channels, mid_channels, kernel_size=1, bias=bias)

        # depthwise conv
        self.depthwise = nn.Conv3d(mid_channels,
                                   mid_channels,
                                   kernel_size=k_size,
                                   padding=padding,
                                   groups=mid_channels)

        # pointwise conv2
        self.pointwise2 = nn.Conv3d(mid_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.pointwise1(x)
        x = self.depthwise(x)
        y = self.pointwise2(x)
        return y


# ===============================
# 3D Spatial Guided Convolution
# ===============================
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"

        padding = kernel_size // 2

        self.conv = nn.Sequential(
            nn.Conv3d(
                in_channels=2,
                out_channels=1,
                kernel_size=kernel_size,
                padding=padding,
                bias=False
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, D, H, W)

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        attention = torch.cat([avg_out, max_out], dim=1)

        attention = self.conv(attention)

        return attention



# ===============================
# 安全获取 GroupNorm 的 groups
# ===============================
def get_valid_group_num(channels, max_groups=8):
    groups = min(max_groups, channels)

    while channels % groups != 0:
        groups -= 1

    return max(groups, 1)


# ===============================
# 3D Normalization Layer
# ===============================
def get_norm(norm_type, channels):
    if norm_type == "GN":
        num_groups = get_valid_group_num(channels, max_groups=8)
        return nn.GroupNorm(
            num_groups=num_groups,
            num_channels=channels
        )
    else:
        return nn.InstanceNorm3d(
            channels,
            affine=True
        )

# ===============================
# 3D Spatial Guided Convolution
# ===============================
class SGConv(nn.Module):
    def __init__(self, in_channels, norm_type='IN', k_size=7):
        super(SGConv, self).__init__()

        mid_channels = max(1, in_channels//8)

        self.block1 = nn.Sequential(
            BottConv(in_channels, in_channels, mid_channels, 3, padding=1),
            get_norm(norm_type=norm_type, channels=in_channels),
            nn.PReLU()
        )

        self.block2 = nn.Sequential(
            BottConv(in_channels, in_channels, mid_channels, 3, padding=1),
            get_norm(norm_type=norm_type, channels=in_channels),
            nn.PReLU()
        )

        self.block3 = nn.Sequential(
            BottConv(in_channels, in_channels, mid_channels, 1, padding=0),
            get_norm(norm_type=norm_type, channels=in_channels),
            nn.PReLU()
        )

        self.block4 = nn.Sequential(
            BottConv(in_channels, in_channels, mid_channels, 1, padding=0),
            get_norm(norm_type=norm_type, channels=in_channels),
            nn.PReLU()
        )

        # 空间引导注意力模块
        self.att = SpatialAttention(kernel_size=k_size)

    def forward(self, x):
        residual = x

        x1 = self.block1(x)
        x1 = self.block2(x1)

        x2 = self.block3(x)

        fusion = x1 + x2
        att = self.att(fusion)

        x = fusion*att
        y = residual + self.block4(x)
        return y

# ===============================
# 测试模块
# ===============================
if __name__ == "__main__":
    x = torch.randn(1, 32, 64, 64, 64)

    model = SGConv(in_channels=32, norm_type="IN", k_size=7)

    with torch.no_grad():
        y = model(x)

    print(model)
    print("Input size:", x.shape)
    print("Output size:", y.shape)

