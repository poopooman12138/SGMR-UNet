import inspect

import torch
import torch.nn as nn

from thop import profile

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
        super(OutputTensorWrapper, self).__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)

        if isinstance(out, list):
            out = out[-1]

        if isinstance(out, tuple):
            out = out[0]

        return out


class FlopsModelWrapper(nn.Module):
    """
    FLOPs 统计专用 wrapper。

    作用：
    1. BasicUNetPlusPlus 可能返回 list，取最后一个输出；
    2. 如果某些模型返回 tuple，只取第一个主分割输出；
    3. 保证 thop.profile 接收到的是 Tensor 输出。
    """

    def __init__(self, model):
        super(FlopsModelWrapper, self).__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)

        if isinstance(out, list):
            out = out[-1]

        if isinstance(out, tuple):
            out = out[0]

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
    输入: [B, 1, D, H, W]
    输出: [B, 1, D, H, W]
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
    BasicUNetPlusPlus 默认可能返回 list，所以用 OutputTensorWrapper 包一层。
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
    """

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
    """

    model = UNETR(
        in_channels=in_channels,
        out_channels=out_channels,
        img_size=img_size,
        feature_size=base_channels,
        hidden_size=768,
        mlp_dim=3072,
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
    1. SwinUNETR 的 feature_size 通常需要能被 12 整除；
    2. 不同 MONAI 版本中 SwinUNETR 的参数略有差异，所以用 inspect 做兼容。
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

    sig = inspect.signature(SwinUNETR.__init__)

    if "img_size" in sig.parameters:
        kwargs["img_size"] = img_size

    supported = set(sig.parameters.keys())
    kwargs = {k: v for k, v in kwargs.items() if k in supported}

    model = SwinUNETR(**kwargs)
    return model


# =========================================================
# 4. 自己的模型
# =========================================================

def get_oursv1(
    in_channel=1,
    out_channel=1,
    base_channels=16,
):
    model = oursv1(
        in_channel=in_channel,
        out_channel=out_channel,
        base_channels=base_channels,
    )
    return model


def get_oursv15(
    in_channel=1,
    out_channel=1,
    base_channels=16,
):
    model = oursv15(
        in_channel=in_channel,
        out_channel=out_channel,
        base_channels=base_channels,
    )
    return model



def get_oursv2(
    in_channel=1,
    out_channel=1,
    base_channels=16,
):
    model = oursv2(
        in_channel=in_channel,
        out_channel=out_channel,
        base_channels=base_channels,
    )
    return model


# =========================================================
# 5. 统一创建模型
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
        "oursv1"
        "oursv2"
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
        model = get_oursv1(
            in_channel=in_channels,
            out_channel=out_channels,
            base_channels=base_channels,
        )

    elif model_name == "oursv2":
        model = get_oursv2(
            in_channel=in_channels,
            out_channel=out_channels,
            base_channels=base_channels,
        )

    elif model_name == "oursv15":
        model = get_oursv15(
            in_channel=in_channels,
            out_channel=out_channels,
            base_channels=base_channels,
        )


    else:
        raise ValueError(
            f"不支持的 model_name: {model_name}\n"
            "可选: unet, attention_unet, unetpp, segresnet, "
            "unetr, swinunetr, oursv1, oursv2"
        )

    return model


# =========================================================
# 6. 参数量与 FLOPs 统计工具
# =========================================================

def count_parameters(model):
    """
    统计模型参数量。
    """

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total_params, trainable_params


def count_flops(
    model,
    input_shape=(1, 1, 128, 128, 128),
    device="cuda",
):
    """
    统计模型计算量。

    注意：
    1. thop 返回的是 MACs；
    2. 很多论文中会直接把 MACs 作为 FLOPs 报告；
    3. 如果严格按一次乘法 + 一次加法计算，则 FLOPs ≈ 2 × MACs；
    4. 建议论文中统一写：FLOPs were measured as MACs using THOP。
    """

    model.eval()

    model_for_flops = FlopsModelWrapper(model).to(device)
    dummy_input = torch.randn(*input_shape).to(device)

    with torch.no_grad():
        macs, _ = profile(
            model_for_flops,
            inputs=(dummy_input,),
            verbose=False,
        )

    macs_g = macs / 1e9
    flops_g = 2 * macs / 1e9

    return macs_g, flops_g


# =========================================================
# 7. 单个模型测试
# =========================================================

def test_model(
    model_name,
    base_channels=16,
    img_size=(128, 128, 128),
    input_shape=(1, 1, 128, 128, 128),
):
    """
    测试单个模型：
        1. 参数量
        2. MACs
        3. FLOPs
        4. 输入输出 shape
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 100)
    print(f"测试模型: {model_name}")
    print(f"使用设备: {device}")
    print(f"base_channels: {base_channels}")
    print(f"img_size: {img_size}")
    print(f"input_shape: {input_shape}")

    model = create_model(
        model_name=model_name,
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        img_size=img_size,
    ).to(device)

    model.eval()

    # 1. 参数量
    total_params, trainable_params = count_parameters(model)

    print(f"总参数量: {total_params / 1e6:.2f} M")
    print(f"可训练参数量: {trainable_params / 1e6:.2f} M")

    # 2. FLOPs / MACs
    try:
        macs_g, flops_g = count_flops(
            model=model,
            input_shape=input_shape,
            device=device,
        )

        print(f"MACs: {macs_g:.2f} G")
        print(f"FLOPs(约等于 2 × MACs): {flops_g:.2f} G")

    except Exception as e:
        print(f"FLOPs 统计失败: {e}")

    # 3. 测试输入输出 shape
    x = torch.randn(*input_shape).to(device)

    with torch.no_grad():
        y = model(x)

    if isinstance(y, list):
        y = y[-1]

    if isinstance(y, tuple):
        y = y[0]

    print("输入 shape:", x.shape)
    print("输出 shape:", y.shape)

    assert y.shape == x.shape, f"输出 shape 不对: {y.shape}, 输入 shape: {x.shape}"

    print(f"{model_name} 测试通过")

    return {
        "model": model_name,
        "base_channels": base_channels,
        "params_M": total_params / 1e6,
        "trainable_params_M": trainable_params / 1e6,
        "macs_G": macs_g if "macs_g" in locals() else None,
        "flops_G": flops_g if "flops_g" in locals() else None,
    }


# =========================================================
# 8. 批量测试所有模型
# =========================================================

def test_all_models():
    """
    批量统计所有模型的 Params、MACs、FLOPs。

    注意：
    base_channels 要和你训练时保持一致。
    """

    img_size = (128, 128, 128)
    input_shape = (1, 1, 128, 128, 128)

    model_configs = [
        ("unet", 32),
        ("attention_unet", 32),
        ("unetpp", 32),
        ("segresnet", 32),
        ("unetr", 16),
        ("swinunetr", 24),
        ("oursv1", 16),
        ("oursv15", 16),
        ("oursv2", 16),
    ]

    results = []

    for model_name, base_channels in model_configs:
        try:
            result = test_model(
                model_name=model_name,
                base_channels=base_channels,
                img_size=img_size,
                input_shape=input_shape,
            )
            results.append(result)

        except RuntimeError as e:
            print("=" * 100)
            print(f"{model_name} 测试失败，可能是显存不足。")
            print(f"错误信息: {e}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print("=" * 100)
            print(f"{model_name} 测试失败。")
            print(f"错误信息: {e}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n")
    print("=" * 100)
    print("最终统计结果汇总")
    print("=" * 100)

    print(
        f"{'Model':<20}"
        f"{'Params(M)':>12}"
        f"{'MACs(G)':>12}"
        f"{'FLOPs(G)':>12}"
    )

    for r in results:
        params_m = r["params_M"]
        macs_g = r["macs_G"]
        flops_g = r["flops_G"]

        macs_text = f"{macs_g:.2f}" if macs_g is not None else "Failed"
        flops_text = f"{flops_g:.2f}" if flops_g is not None else "Failed"

        print(
            f"{r['model']:<20}"
            f"{params_m:>12.2f}"
            f"{macs_text:>12}"
            f"{flops_text:>12}"
        )


# =========================================================
# 9. 主函数
# =========================================================

if __name__ == "__main__":
    test_all_models()