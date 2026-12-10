import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """
    3D Attention Gate

    用法:
        skip_att = AG(skip, gate)

    输入:
        skip: 编码器跳连特征，形状 (B, F_l, D, H, W)
        gate: 解码器上采样特征，形状 (B, F_g, D, H, W)

    输出:
        skip_att: 加权后的 skip 特征，形状 (B, F_l, D, H, W)
    """

    def __init__(self, F_g, F_l, F_int=None):
        super(AttentionGate, self).__init__()

        if F_int is None:
            F_int = max(F_l // 2, 8)

        # decoder gate 分支
        self.W_g = nn.Sequential(
            nn.Conv3d(
                F_g,
                F_int,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.InstanceNorm3d(F_int, affine=True)
        )

        # encoder skip 分支
        self.W_x = nn.Sequential(
            nn.Conv3d(
                F_l,
                F_int,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.InstanceNorm3d(F_int, affine=True)
        )

        # attention map
        self.psi = nn.Sequential(
            nn.Conv3d(
                F_int,
                1,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True
            ),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, skip, gate):
        """
        skip: encoder feature
        gate: decoder feature
        """

        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(
                gate,
                size=skip.shape[2:],
                mode="trilinear",
                align_corners=False
            )

        g1 = self.W_g(gate)
        x1 = self.W_x(skip)

        att = self.relu(g1 + x1)
        att = self.psi(att)

        skip_att = skip * att

        return skip_att


if __name__ == "__main__":
    skip = torch.randn(1, 32, 64, 64, 64)
    gate = torch.randn(1, 32, 64, 64, 64)

    model = AttentionGate(F_g=32, F_l=32)

    with torch.no_grad():
        out = model(skip, gate)

    print("skip shape:", skip.shape)
    print("gate shape:", gate.shape)
    print("out shape:", out.shape)