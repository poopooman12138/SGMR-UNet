import torch
import torch.nn as nn
import torch.nn.functional as F

from Module.Spatial_Guided_Conv import SGConv
from Module.MultiHeadCRA import MHCRB



class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num=0):
        super(ConvBlock, self).__init__()
        if num == 0:
            self.conv = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
                nn.PReLU(),

                nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.InstanceNorm3d(out_channels, affine=True),
                nn.PReLU(),
            )
        elif num == 1:
            self.conv = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
                nn.PReLU(),

                SGConv(out_channels, norm_type='IN', k_size=7),
            )
        elif num == 2:
            self.conv = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
                nn.PReLU(),

                SGConv(out_channels, norm_type='IN', k_size=7),
                SGConv(out_channels, norm_type='IN', k_size=7),
            )



    def forward(self, x):
        return self.conv(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num=0):
        super(EncoderBlock, self).__init__()
        self.conv = ConvBlock(in_channels, out_channels, num=num)
        self.down = nn.MaxPool3d(2, 2)

    def forward(self, x):
        skip = self.conv(x)
        down = self.down(skip)
        return skip, down

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, num=0, use_mhcrb=False):
        super(DecoderBlock, self).__init__()

        self.up = nn.ConvTranspose3d(in_channels, out_channels, 2, 2)
        self.conv = ConvBlock(out_channels+skip_channels, out_channels, num=num)
        if use_mhcrb:
            self.mhcrb = MHCRB(in_channels=out_channels,
                               reduction=4,
                               num_heads=4,
                               norm_type='IN',
                               mlp_ratio=4,
                               dropout=0.1)
        else:
            self.mhcrb = nn.Identity()

    def forward(self, x, skip):
        x1 = self.up(x)
        x = self.conv(torch.cat([x1, skip], dim=1))
        y = self.mhcrb(x)
        return y

class oursv2(nn.Module):
    def __init__(self, in_channel=1, out_channel=1, base_channels=16):
        super(oursv2, self).__init__()

        # 编码器
        self.enc1 = EncoderBlock(in_channel, base_channels, num=0)
        self.enc2 = EncoderBlock(base_channels, base_channels*2, num=1)
        self.enc3 = EncoderBlock(base_channels*2, base_channels*4, num=1)
        self.enc4 = EncoderBlock(base_channels*4, base_channels*8, num=1)

        # 瓶颈层
        self.bottle = ConvBlock(base_channels*8, base_channels*10, num=2)

        # 解码器
        self.dec4 = DecoderBlock(
            in_channels=base_channels * 10,
            skip_channels=base_channels * 8,
            out_channels=base_channels * 8,
            num=0,
            use_mhcrb=True
        )

        self.dec3 = DecoderBlock(
            in_channels=base_channels * 8,
            skip_channels=base_channels * 4,
            out_channels=base_channels * 4,
            num=0,
            use_mhcrb=True
        )

        self.dec2 = DecoderBlock(
            in_channels=base_channels * 4,
            skip_channels=base_channels * 2,
            out_channels=base_channels * 2,
            num=0,
            use_mhcrb=True
        )

        self.dec1 = DecoderBlock(
            in_channels=base_channels * 2,
            skip_channels=base_channels,
            out_channels=base_channels,
            num=0
        )

        # segmentation head
        self.head = nn.Conv3d(
            base_channels,
            out_channel,
            kernel_size=1
        )

    def forward(self, x):
        skip1, x = self.enc1(x)
        skip2, x = self.enc2(x)
        skip3, x = self.enc3(x)
        skip4, x = self.enc4(x)

        bottle = self.bottle(x)

        x = self.dec4(bottle, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)

        # 输出logits
        y = self.head(x)
        return y

if __name__ == '__main__':
    model = oursv2(base_channels=16)

    x_ = torch.randn(1, 1, 128, 128, 128)

    with torch.no_grad():
        y_ = model(x_)

    print("输入尺寸:", x_.shape)
    print("输出尺寸:", y_.shape)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("总参数量:", total_params/1e6, 'M')
    print("可训练参数量:", trainable_params/1e6, 'M')