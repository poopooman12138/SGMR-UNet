import os
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

from monai.metrics import (
    compute_dice,
    compute_hausdorff_distance,
    compute_average_surface_distance,
)

# 改成你自己的模型文件名
# 如果 create_model 在 model_monai.py 里，就保持这样
from model_monai import create_model


# =========================================================
# 1. 路径配置
# =========================================================

ROOT_DIR = r"D:\pythoncase\cervical_PTV"

TEST_IMAGES_NPY = os.path.join(ROOT_DIR, "npy","128","test","image_test.npy")
TEST_LABELS_NPY = os.path.join(ROOT_DIR, "npy","128","test","label_test.npy")

CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
SAVE_DIR = os.path.join(ROOT_DIR, "metrics")
os.makedirs(SAVE_DIR, exist_ok=True)

IMG_SIZE = (128, 128, 128)

# 这里要和你之前测试 HD95 / Surface Distance 时保持一致
# 如果你之前是在 128^3 resize 后直接算，就先用 (1.0, 1.0, 1.0)
# 如果你之前按真实 mm 计算，就改成真实 spacing
SPACING = (1.2, 1.2, 1.2)

THRESHOLD = 0.5


# =========================================================
# 2. 模型配置
# =========================================================
# 注意：
# base_channels 必须和训练时完全一致。
# 你前面 UNet 报错，就是因为权重是 base_channels=32，
# 但测试脚本创建成了 base_channels=16。

MODEL_CONFIGS = [
    {
        "model_name": "unet",
        "base_channels": 32,
        "ckpt_path": os.path.join(CKPT_DIR, "unet_best_model.pth"),
        "save_csv": os.path.join(SAVE_DIR, "metrics_unet.csv"),
    },
    {
        "model_name": "attention_unet",
        "base_channels": 16,
        "ckpt_path": os.path.join(CKPT_DIR, "attunet_best_model.pth"),
        "save_csv": os.path.join(SAVE_DIR, "metrics_attention_unet.csv"),
    },
    {
        "model_name": "unetpp",
        "base_channels": 16,
        "ckpt_path": os.path.join(CKPT_DIR, "unetpp_best_model.pth"),
        "save_csv": os.path.join(SAVE_DIR, "metrics_unetpp.csv"),
    },
    {
        "model_name": "segresnet",
        "base_channels": 16,
        "ckpt_path": os.path.join(CKPT_DIR, "segresnet_best_model.pth"),
        "save_csv": os.path.join(SAVE_DIR, "metrics_segresnet.csv"),
    },
    {
        "model_name": "unetr",
        "base_channels": 16,
        "ckpt_path": os.path.join(CKPT_DIR, "unetr_best_model.pth"),
        "save_csv": os.path.join(SAVE_DIR, "metrics_unetr.csv"),
    },
    {
        "model_name": "swinunetr",
        "base_channels": 24,
        "ckpt_path": os.path.join(CKPT_DIR, "swinunetr_best_model.pth"),
        "save_csv": os.path.join(SAVE_DIR, "metrics_swinunetr.csv"),
    },
    {
        "model_name": "oursv2",
        "base_channels": 16,
        "ckpt_path": os.path.join(CKPT_DIR, "oursv2_best_model.pth"),
        "save_csv": os.path.join(SAVE_DIR, "metrics_oursv2.csv"),
    },
]


# =========================================================
# 3. Dataset
# =========================================================

class NpyTestDataset(Dataset):
    def __init__(self, images_npy, labels_npy):
        self.images = np.load(images_npy)
        self.labels = np.load(labels_npy)

        assert len(self.images) == len(self.labels), "images 和 labels 数量不一致"

        self.case_ids = [f"case_{i:03d}" for i in range(len(self.images))]

        print("images shape:", self.images.shape)
        print("labels shape:", self.labels.shape)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        # 兼容 [D,H,W] 和 [1,D,H,W]
        if image.ndim == 3:
            image = image[None, ...]
        if label.ndim == 3:
            label = label[None, ...]

        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).float()
        label = (label > 0.5).float()

        return {
            "image": image,
            "label": label,
            "case_id": self.case_ids[idx],
        }


# =========================================================
# 4. 加载权重
# =========================================================

def load_checkpoint(model, ckpt_path, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到权重文件: {ckpt_path}")

    # 兼容新版和旧版 torch
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    # 去掉 DataParallel 的 module.
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k.replace("module.", "", 1)
        new_state_dict[k] = v

    try:
        model.load_state_dict(new_state_dict, strict=True)
    except RuntimeError as e:
        print("\n权重加载失败。常见原因：")
        print("1. base_channels 和训练时不一致；")
        print("2. model_name 和权重文件不对应；")
        print("3. 模型代码改过，和训练时结构不一致。")
        print("\n当前权重路径:", ckpt_path)
        raise e

    return model


# =========================================================
# 5. 输出处理
# =========================================================

def get_seg_output(output):
    # UNet++ 可能返回 list
    if isinstance(output, list):
        output = output[-1]

    # 某些模型可能返回 tuple
    if isinstance(output, tuple):
        output = output[0]

    return output


def safe_float(x):
    x = torch.as_tensor(x).detach().cpu().numpy()
    x = np.asarray(x).reshape(-1)

    if len(x) == 0:
        return np.nan

    value = float(x[0])

    if np.isinf(value):
        return np.nan

    return value


# =========================================================
# 6. 计算单个病例指标
# =========================================================

def compute_case_metrics(pred_bin, label_bin):
    """
    pred_bin:  [1, 1, D, H, W]
    label_bin: [1, 1, D, H, W]
    """

    dice = compute_dice(
        y_pred=pred_bin,
        y=label_bin,
        include_background=True,
    )

    hd95 = compute_hausdorff_distance(
        y_pred=pred_bin,
        y=label_bin,
        include_background=True,
        percentile=95,
        spacing=SPACING,
    )

    surface_distance = compute_average_surface_distance(
        y_pred=pred_bin,
        y=label_bin,
        include_background=True,
        symmetric=True,
        spacing=SPACING,
    )

    dice_value = safe_float(dice)
    hd95_value = safe_float(hd95)
    surface_distance_value = safe_float(surface_distance)

    return dice_value, hd95_value, surface_distance_value


# =========================================================
# 7. 测试单个模型并保存 csv
# =========================================================

def save_metrics_for_one_model(config, test_loader, device):
    model_name = config["model_name"]
    base_channels = config["base_channels"]
    ckpt_path = config["ckpt_path"]
    save_csv = config["save_csv"]

    print("=" * 100)
    print(f"开始测试模型: {model_name}")
    print(f"base_channels: {base_channels}")
    print(f"权重路径: {ckpt_path}")
    print(f"保存路径: {save_csv}")

    model = create_model(
        model_name=model_name,
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        img_size=IMG_SIZE,
    ).to(device)

    model = load_checkpoint(model, ckpt_path, device)
    model.eval()

    rows = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Testing {model_name}"):
            image = batch["image"].to(device)
            label = batch["label"].to(device)
            case_id = batch["case_id"][0]

            output = model(image)
            output = get_seg_output(output)

            pred_prob = torch.sigmoid(output)
            pred_bin = (pred_prob > THRESHOLD).float()
            label_bin = (label > 0.5).float()

            dice, hd95, surface_distance = compute_case_metrics(
                pred_bin=pred_bin,
                label_bin=label_bin,
            )

            rows.append({
                "case_id": case_id,
                "dice": dice,
                "hd95": hd95,
                "surface_distance": surface_distance,
            })

    df = pd.DataFrame(rows)
    df.to_csv(save_csv, index=False, encoding="utf-8-sig")

    print(f"{model_name} csv 已保存: {save_csv}")
    print(f"Dice mean: {df['dice'].mean():.4f}")
    print(f"HD95 mean: {df['hd95'].mean():.4f}")
    print(f"Surface Distance mean: {df['surface_distance'].mean():.4f}")

    return df


# =========================================================
# 8. 主函数
# =========================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    test_dataset = NpyTestDataset(
        images_npy=TEST_IMAGES_NPY,
        labels_npy=TEST_LABELS_NPY,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    print(f"测试集病例数: {len(test_dataset)}")

    for config in MODEL_CONFIGS:
        save_metrics_for_one_model(
            config=config,
            test_loader=test_loader,
            device=device,
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("=" * 100)
    print("所有模型逐病例指标 csv 已生成完成")


if __name__ == "__main__":
    main()