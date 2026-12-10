import torch
import torch.nn as nn
import torch.nn.functional as F



# ============================
# 3D Norm
# ============================
def get_valid_group_num(channels, max_groups=8):
    groups = min(max_groups, channels)

    while channels % groups != 0:
        groups -= 1

    return max(groups, 1)


def get_norm_3d(norm_type, channels):
    if norm_type == "GN":
        groups = get_valid_group_num(channels, max_groups=8)
        return nn.GroupNorm(
            num_groups=groups,
            num_channels=channels
        )
    elif norm_type == "IN":
        return nn.InstanceNorm3d(
            channels,
            affine=True
        )
    else:
        raise ValueError("norm_type must be 'GN' or 'IN'")




class MultiHeadCRA(nn.Module):
    def __init__(self, in_channels, reduction=4, num_heads=4):
        super(MultiHeadCRA, self).__init__()

        assert in_channels % num_heads == 0, 'in_channels should be divisible by num_heads'

        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        self.reduce_dim = max(1, self.head_dim // reduction)

        # 为每个头定义缩减后的查询、键和值投影
        self.q = nn.ModuleList([nn.Linear(self.head_dim, self.reduce_dim) for _ in range(num_heads)])
        self.k = nn.ModuleList([nn.Linear(self.head_dim, self.reduce_dim) for _ in range(num_heads)])
        self.v = nn.ModuleList([nn.Linear(self.head_dim, self.head_dim) for _ in range(num_heads)])


        # 残差缩放系数，初始化为 0，训练更稳定
        self.gamma = nn.Parameter(torch.zeros(1))


    def forward(self, x):

        residual = x

        b, c, d, h, w =x.size()
        input_flat =x.view(b, c, -1)

        # 将通道划分为多个头
        head_outputs = []
        for i in range(self.num_heads):
            start = i * self.head_dim
            end = (i+1) * self.head_dim

            # (B, head_dim, N)
            head_input = input_flat[:, start:end, :]

            # 全局平均池化，得到该 head 的全局通道描述
            # (B, head_dim, 1)
            avg_pool = torch.mean(
                head_input,
                dim=-1,
                keepdim=True
            )
            query = self.q[i](head_input.permute(0, 2, 1))          # (B, N, reduce_dim)
            key = self.k[i](avg_pool.permute(0, 2, 1))              # (B, 1, reduce_dim)
            value = self.v[i](avg_pool.permute(0, 2, 1))            # (B, 1, head_dim)

            # attention_map: (B, N, 1)
            attention_map = torch.softmax(
                torch.bmm(query, key.permute(0, 2, 1)),
                dim=1
            )
            # head_output: (B, N, head_dim)
            head_output = torch.bmm(
                attention_map,
                value
            )
            # (B, head_dim, N)
            head_output = head_output.permute(0, 2, 1).contiguous()
            head_outputs.append(head_output)

        # 合并所有头并还原形状
        # (B, C, N)
        out = torch.cat(head_outputs, dim=1)
        # (B, C, D, H, W)
        out = out.view(b, c, d, h, w)
        # 残差输出，防止注意力一开始破坏原特征
        out = residual + self.gamma * out
        return out


# ============================
# 3D MLP
# ============================
class MLP(nn.Module):
    def __init__(self, in_channels, mlp_ratio=4.0, dropout=0.0):
        super(MLP, self).__init__()

        hidden_channels = int(in_channels * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Conv3d(
                in_channels,
                hidden_channels,
                kernel_size=1,
                bias=False
            ),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Conv3d(
                hidden_channels,
                in_channels,
                kernel_size=1,
                bias=False
            ),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.mlp(x)



# ============================
# MHCRB: Multi-Head Channel-Reduced Recalibration Block
# ============================
class MHCRB(nn.Module):
    """
    Multi-Head Channel-Reduced Recalibration Block

    输入:
        x: (B, C, D, H, W)

    输出:
        y: (B, C, D, H, W)
    """

    def __init__(
        self,
        in_channels,
        reduction=4,
        num_heads=4,
        norm_type="IN",
        mlp_ratio=4.0,
        dropout=0.0
    ):
        super(MHCRB, self).__init__()

        self.norm1 = get_norm_3d(
            norm_type,
            in_channels
        )

        self.attn = MultiHeadCRA(
            in_channels=in_channels,
            reduction=reduction,
            num_heads=num_heads
        )

        self.norm2 = get_norm_3d(
            norm_type,
            in_channels
        )

        self.mlp = MLP(
            in_channels=in_channels,
            mlp_ratio=mlp_ratio,
            dropout=dropout
        )

        # Layer scale，初始化为 0，训练前期更稳定
        self.gamma1 = nn.Parameter(torch.zeros(1))
        self.gamma2 = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Attention branch
        x = x + self.gamma1 * self.attn(self.norm1(x))

        # MLP branch
        y = x + self.gamma2 * self.mlp(self.norm2(x))

        return y




if __name__ == '__main__':
    x = torch.randn(1, 64, 32, 32, 32)

    model = MHCRB(
        in_channels=64,
        reduction=4,
        num_heads=4,
        norm_type="IN",
        mlp_ratio=2.0,
        dropout=0.0
    )

    with torch.no_grad():
        y = model(x)

    print("input size:", x.shape)
    print("output size:", y.shape)

    total_params = sum(p.numel() for p in model.parameters())
    print("params:", total_params)