import inspect

import torch
import torch.nn as nn

from monai.networks.nets import UNet
from monai.networks.nets import AttentionUnet
from monai.networks.nets import BasicUNetPlusPlus
from monai.networks.nets import SegResNet
from monai.networks.nets import UNETR
from monai.networks.nets import SwinUNETR

from model_oursv1 import oursv1
from model_oursv15 import oursv15
from model_oursv2 import oursv2



# =========================================================
# 1. 统一处理某些模型的输出
# =========================================================

class OutputTensorWrapper(nn.Module):
    """
    有些 MONAI 网络，例如 BasicUNetPlusPlus，forward 返回 list。
    训练代码一般希望得到 Tensor，所以这里统一取最后一个输出。
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, list):
            out = out[-1]
        return out


# =========================================================
# 2. CNN 类模型
# =========================================================

def get_unet3d(
    in_channels=1,
    out_channels=1,
    base_channels=16,
):
    """
    MONAI 3D U-Net
    输入:  [B, 1, D, H, W]
    输出:  [B, 1, D, H, W]
    """

    model = UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ),
        strides=(2, 2, 2, 2),
        norm="INSTANCE",
        dropout=0.0,
    )

    return model


def get_attention_unet3d(
    in_channels=1,
    out_channels=1,
    base_channels=16,
):
    """
    MONAI 3D Attention U-Net
    """

    model = AttentionUnet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ),
        strides=(2, 2, 2, 2),
        dropout=0.0,
    )

    return model


def get_unetplusplus3d(
    in_channels=1,
    out_channels=1,
    base_channels=16,
):
    """
    MONAI 3D UNet++
    BasicUNetPlusPlus 默认返回 list，所以用 OutputTensorWrapper 包一层。
    """

    model = BasicUNetPlusPlus(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        features=(
            base_channels,
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels,
        ),
        deep_supervision=False,
        norm=("instance", {"affine": True}),
        dropout=0.0,
    )

    model = OutputTensorWrapper(model)
    return model


def get_segresnet3d(
    in_channels=1,
    out_channels=1,
    base_channels=16,
):
    """
    MONAI 3D SegResNet

    6G 显存建议先用 base_channels=8。
    """

    # GroupNorm 的 num_groups 不能大于通道数，也最好能整除通道数。
    # base_channels=8 或 16 时 num_groups=8 都可以。
    num_groups = 8 if base_channels >= 8 and base_channels % 8 == 0 else 1

    model = SegResNet(
        spatial_dims=3,
        init_filters=base_channels,
        in_channels=in_channels,
        out_channels=out_channels,
        dropout_prob=0.0,
        act=("RELU", {"inplace": True}),
        norm=("GROUP", {"num_groups": num_groups}),
        use_conv_final=True,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        upsample_mode="nontrainable",
    )

    return model


# =========================================================
# 3. Transformer 类模型
# =========================================================

def get_unetr3d(
    in_channels=1,
    out_channels=1,
    base_channels=16,
    img_size=(128, 128, 128),
):
    """
    MONAI 3D UNETR

    注意：UNETR 比普通 UNet 更吃显存。
    6G 显存建议：
        MODEL_NAME = "unetr"
        BASE_CHANNELS = 8
        BATCH_SIZE = 1
    """

    model = UNETR(
        in_channels=in_channels,
        out_channels=out_channels,
        img_size=img_size,
        feature_size=base_channels,
        hidden_size=384,
        mlp_dim=1536,
        num_heads=12,
        norm_name="instance",
        conv_block=True,
        res_block=True,
        dropout_rate=0.0,
    )

    return model


def get_swinunetr3d(
    in_channels=1,
    out_channels=1,
    base_channels=24,
    img_size=(128, 128, 128),
):
    """
    MONAI 3D SwinUNETR

    注意：
    1. SwinUNETR 的 feature_size 通常需要能被 12 整除。
    2. 6G 显存建议 base_channels=24，并开启 use_checkpoint=True。
    3. 不同 MONAI 版本中 SwinUNETR 的参数略有差异，下面用 inspect 做兼容。
    """

    if base_channels % 12 != 0:
        raise ValueError(
            "SwinUNETR 的 base_channels 建议能被 12 整除，"
            f"当前 base_channels={base_channels}。建议设置 BASE_CHANNELS=24。"
        )

    kwargs = {
        "spatial_dims": 3,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "feature_size": base_channels,
        "use_checkpoint": True,
        "drop_rate": 0.0,
        "attn_drop_rate": 0.0,
        "dropout_path_rate": 0.0,
    }

    # 兼容旧版 MONAI：旧版 SwinUNETR 需要 img_size，新版可能已经移除 img_size。
    sig = inspect.signature(SwinUNETR.__init__)
    if "img_size" in sig.parameters:
        kwargs["img_size"] = img_size

    # 过滤掉当前 MONAI 版本不支持的参数，避免因为版本差异报错。
    supported = set(sig.parameters.keys())
    kwargs = {k: v for k, v in kwargs.items() if k in supported}

    model = SwinUNETR(**kwargs)
    return model



def get_oursv1(in_channel=1, out_channel=1, base_channels=16):
    model = oursv1(in_channel=in_channel,
                   out_channel=out_channel,
                   base_channels=base_channels)
    return model


def get_oursv15(in_channel=1, out_channel=1, base_channels=16):
    model = oursv15(in_channel=in_channel,
                   out_channel=out_channel,
                   base_channels=base_channels)
    return model


def get_oursv2(in_channel=1, out_channel=1, base_channels=16):
    model = oursv2(in_channel=in_channel,
                   out_channel=out_channel,
                   base_channels=base_channels)
    return model






# =========================================================
# 4. 统一创建模型
# =========================================================

def create_model(
    model_name="unet",
    in_channels=1,
    out_channels=1,
    base_channels=16,
    img_size=(128, 128, 128),
):
    """
    model_name 可选：
        "unet"
        "attention_unet" / "attunet"
        "unetpp" / "unet++" / "unetplusplus"
        "segresnet" / "seg_resnet"
        "unetr"
        "swinunetr" / "swin_unetr"
    """

    model_name = model_name.lower()

    if model_name == "unet":
        model = get_unet3d(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )

    elif model_name in ["attention_unet", "attunet"]:
        model = get_attention_unet3d(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )

    elif model_name in ["unetpp", "unet++", "unetplusplus"]:
        model = get_unetplusplus3d(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )

    elif model_name in ["segresnet", "seg_resnet"]:
        model = get_segresnet3d(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )

    elif model_name == "unetr":
        model = get_unetr3d(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            img_size=img_size,
        )

    elif model_name in ["swinunetr", "swin_unetr"]:
        model = get_swinunetr3d(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            img_size=img_size,
        )

    elif model_name == "oursv1":
        model = get_oursv1(in_channel=in_channels,
                           out_channel=out_channels,
                           base_channels=base_channels)

    elif model_name == "oursv15":
        model = get_oursv15(in_channel=in_channels,
                           out_channel=out_channels,
                           base_channels=base_channels)


    elif model_name == "oursv2":
        model = get_oursv2(in_channel=in_channels,
                           out_channel=out_channels,
                           base_channels=base_channels)




    else:
        raise ValueError(
            f"不支持的 model_name: {model_name}, "
            "\n可选: unet, attention_unet, unetpp, segresnet, unetr, swinunetr"
            "oursv1, oursv2"
        )

    return model


# =========================================================
# 5. 测试工具
# =========================================================

def count_parameters(model):
    """
    统计模型参数量。
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def test_model(
    model_name,
    base_channels=16,
    img_size=(128, 128, 128),
    input_shape=(1, 1, 128, 128, 128),
):
    """
    测试模型输入输出 shape。

    如果 6G 显存测试 UNETR / SwinUNETR OOM，可以先把 input_shape 改成：
        (1, 1, 96, 96, 96)
    同时训练数据也需要对应预处理成 96^3。
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 100)
    print(f"测试模型: {model_name}")
    print(f"使用设备: {device}")
    print(f"base_channels: {base_channels}")

    model = create_model(
        model_name=model_name,
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        img_size=img_size,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"总参数量: {total_params / 1e6:.2f} M")
    print(f"可训练参数量: {trainable_params / 1e6:.2f} M")

    x = torch.randn(*input_shape).to(device)

    with torch.no_grad():
        y = model(x)

    # BasicUNetPlusPlus 之类可能返回 list
    if isinstance(y, list):
        y = y[-1]

    # oursv3 返回 tuple: (seg_logits, edge_logits)
    if isinstance(y, tuple):
        seg_logits = y[0]
        edge_logits = y[1]
    else:
        seg_logits = y
        edge_logits = None

    print("输入 shape:", x.shape)
    print("分割输出 shape:", seg_logits.shape)

    if edge_logits is not None:
        print("边界输出 shape:", edge_logits.shape)

    assert seg_logits.shape == x.shape, f"分割输出 shape 不对: {seg_logits.shape}"

    if edge_logits is not None:
        assert edge_logits.shape == x.shape, f"边界输出 shape 不对: {edge_logits.shape}"

    print(f"{model_name} 测试通过")


if __name__ == "__main__":

    # test_model("unet", base_channels=32)                # 总参数量: 7.91 M
    # test_model("attention_unet", base_channels=32)      # 总参数量: 23.63 M
    # test_model("unetpp", base_channels=32)              # 总参数量: 6.98 M
    # test_model("segresnet", base_channels=32)           # 总参数量: 18.80 M


    test_model("unetr", base_channels=16)               # 总参数量: 121.35 M
    # test_model("swinunetr", base_channels=24)           # 总参数量: 15.70 M

    # test_model('oursv1', base_channels=16)              # 总参数量: 3.46 M
    # test_model('oursv15', base_channels=16)              # 总参数量: 5.83 M
    # test_model('oursv2', base_channels=16)              # 总参数量: 3.64 M
