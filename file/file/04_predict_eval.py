import os
import csv
import math
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch

from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric, MeanIoU

from model_monai import create_model


# =========================================================
# 1. 路径设置
# =========================================================

BASE_DIR = r"D:\pythoncase\cervical_PTV"

TEST_IMAGE_PATH = os.path.join(BASE_DIR, "npy", "128", "test", "image_test.npy")
TEST_LABEL_PATH = os.path.join(BASE_DIR, "npy", "128", "test", "label_test.npy")

CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "oursv15_best_model.pth")

OUT_DIR = os.path.join(BASE_DIR, "results", "oursv15")
PRED_DIR = os.path.join(OUT_DIR, "pred_npy")
VIS_DIR = os.path.join(OUT_DIR, "vis")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)


# =========================================================
# 2. 参数
# =========================================================

THRESHOLD = 0.5

# 如果 checkpoint 里保存了这些参数，会自动读取；
# 如果没有，就用这里的默认值。
MODEL_NAME = "oursv15"
BASE_CHANNELS = 16
IN_CHANNELS = 1
OUT_CHANNELS = 1


# =========================================================
# 3. 工具函数
# =========================================================

def get_logits(model_output):
    """
    统一取主分割输出。

    普通 MONAI 网络:
        model_output = logits

    UNet++:
        model_output = list，取最后一个

    oursv3:
        model_output = (seg_logits, edge_logits)，只取 seg_logits
    """
    if isinstance(model_output, list):
        return model_output[-1]

    if isinstance(model_output, tuple):
        return model_output[0]

    return model_output

def safe_float(x):
    if isinstance(x, tuple):
        x = x[0]

    if torch.is_tensor(x):
        x = x.detach().cpu()

        if x.numel() == 0:
            return np.nan

        x = x.float().mean().item()

    try:
        x = float(x)
    except Exception:
        return np.nan

    if math.isnan(x) or math.isinf(x):
        return np.nan

    return x


def nanmean(values):
    values = np.array(values, dtype=np.float32)

    if np.all(np.isnan(values)):
        return np.nan

    return float(np.nanmean(values))


def format_metric(x):
    try:
        if math.isnan(float(x)):
            return "nan"
    except Exception:
        return "nan"

    return f"{float(x):.4f}"


def build_metrics():
    dice_metric = DiceMetric(
        include_background=True,
        reduction="mean",
        ignore_empty=False
    )

    iou_metric = MeanIoU(
        include_background=True,
        reduction="mean",
        ignore_empty=False
    )

    hd95_metric = HausdorffDistanceMetric(
        include_background=True,
        distance_metric="euclidean",
        percentile=95,
        directed=False,
        reduction="mean",
        get_not_nans=False
    )

    asd_metric = SurfaceDistanceMetric(
        include_background=True,
        symmetric=True,
        distance_metric="euclidean",
        reduction="mean",
        get_not_nans=False
    )

    return dice_metric, iou_metric, hd95_metric, asd_metric


@torch.no_grad()
def compute_one_case_metrics(pred, label, dice_metric, iou_metric, hd95_metric, asd_metric):
    """
    pred:  [1, 1, D, H, W]
    label: [1, 1, D, H, W]
    """

    pred = (pred > 0).float()
    label = (label > 0).float()

    dice_metric.reset()
    dice_metric(y_pred=pred, y=label)
    dice = safe_float(dice_metric.aggregate())
    dice_metric.reset()

    iou_metric.reset()
    iou_metric(y_pred=pred, y=label)
    meaniou = safe_float(iou_metric.aggregate())
    iou_metric.reset()

    pred_sum = pred.sum().item()
    label_sum = label.sum().item()

    if pred_sum == 0 or label_sum == 0:
        return dice, meaniou, np.nan, np.nan

    try:
        hd95_metric.reset()
        hd95_metric(y_pred=pred, y=label)
        hd95 = safe_float(hd95_metric.aggregate())
        hd95_metric.reset()
    except Exception:
        hd95 = np.nan
        hd95_metric.reset()

    try:
        asd_metric.reset()
        asd_metric(y_pred=pred, y=label)
        asd = safe_float(asd_metric.aggregate())
        asd_metric.reset()
    except Exception:
        asd = np.nan
        asd_metric.reset()

    return dice, meaniou, hd95, asd


def find_best_slice(mask_3d):
    """
    mask_3d: [D, H, W]
    找 mask 面积最大的 z 层。
    """
    area = mask_3d.sum(axis=(1, 2))

    if area.max() > 0:
        return int(area.argmax())

    return mask_3d.shape[0] // 2


def visualize_prediction(image, label, pred, case_idx, save_dir):
    """
    image: [1, D, H, W]
    label: [1, D, H, W]
    pred:  [1, D, H, W]

    显示：
        CT 灰度图
        GT 绿色轮廓
        Pred 红色轮廓
    """

    image_3d = image[0]
    label_3d = label[0]
    pred_3d = pred[0]

    # 优先找真实标签最大的切片；如果真实标签为空，就找预测最大的切片
    if label_3d.sum() > 0:
        z = find_best_slice(label_3d)
    elif pred_3d.sum() > 0:
        z = find_best_slice(pred_3d)
    else:
        z = image_3d.shape[0] // 2

    img_slice = image_3d[z]
    label_slice = label_3d[z]
    pred_slice = pred_3d[z]

    plt.figure(figsize=(6, 6))
    plt.imshow(img_slice, cmap="gray")

    if np.any(label_slice > 0):
        plt.contour(label_slice, levels=[0.5], colors="g", linewidths=1.5)

    if np.any(pred_slice > 0):
        plt.contour(pred_slice, levels=[0.5], colors="r", linewidths=1.5)

    plt.title(f"case {case_idx} | z={z} | green=GT, red=Pred")
    plt.axis("off")
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"case_{case_idx}_z{z}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# =========================================================
# 4. 加载模型
# =========================================================

def load_model(device):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    model_name = checkpoint.get("model_name", MODEL_NAME)
    base_channels = checkpoint.get("base_channels", BASE_CHANNELS)
    in_channels = checkpoint.get("in_channels", IN_CHANNELS)
    out_channels = checkpoint.get("out_channels", OUT_CHANNELS)

    print("=" * 80)
    print("加载模型")
    print("checkpoint:", CHECKPOINT_PATH)
    print("model_name:", model_name)
    print("base_channels:", base_channels)

    model = create_model(
        model_name=model_name,
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    return model


# =========================================================
# 5. 主预测评估
# =========================================================

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    images = np.load(TEST_IMAGE_PATH, mmap_mode="r")
    labels = np.load(TEST_LABEL_PATH, mmap_mode="r")

    print("=" * 80)
    print("测试集数据")
    print("images shape:", images.shape)
    print("labels shape:", labels.shape)

    assert images.shape == labels.shape, "image_test 和 label_test shape 不一致"
    assert len(images.shape) == 5, "数据必须是 [N, 1, D, H, W]"

    model = load_model(device)

    dice_metric, iou_metric, hd95_metric, asd_metric = build_metrics()

    num_cases = len(images)

    prob_all = np.zeros_like(images, dtype=np.float32)
    pred_all = np.zeros_like(labels, dtype=np.uint8)

    rows = []

    dices = []
    meanious = []
    hd95s = []
    asds = []

    for i in tqdm(range(num_cases), desc="Predict and evaluate"):
        image_np = images[i].astype(np.float32)  # [1,D,H,W]
        label_np = labels[i].astype(np.float32)  # [1,D,H,W]

        image_tensor = torch.from_numpy(image_np).unsqueeze(0).to(device)  # [1,1,D,H,W]
        label_tensor = torch.from_numpy(label_np).unsqueeze(0).to(device)  # [1,1,D,H,W]

        output = model(image_tensor)
        logits = get_logits(output)

        prob_tensor = torch.sigmoid(logits)
        pred_tensor = (prob_tensor > THRESHOLD).float()

        dice, meaniou, hd95, asd = compute_one_case_metrics(
            pred=pred_tensor,
            label=label_tensor,
            dice_metric=dice_metric,
            iou_metric=iou_metric,
            hd95_metric=hd95_metric,
            asd_metric=asd_metric
        )

        prob_np = prob_tensor.squeeze(0).cpu().numpy().astype(np.float32)  # [1,D,H,W]
        pred_np = pred_tensor.squeeze(0).cpu().numpy().astype(np.uint8)    # [1,D,H,W]

        prob_all[i] = prob_np
        pred_all[i] = pred_np

        dices.append(dice)
        meanious.append(meaniou)
        hd95s.append(hd95)
        asds.append(asd)

        rows.append({
            "case_index": i,
            "dice": dice,
            "meaniou": meaniou,
            "hd95": hd95,
            "asd": asd,
            "pred_voxels": int(pred_np.sum()),
            "label_voxels": int(label_np.sum()),
        })

        visualize_prediction(
            image=image_np,
            label=label_np,
            pred=pred_np,
            case_idx=i,
            save_dir=VIS_DIR
        )

    prob_path = os.path.join(PRED_DIR, "prob_test.npy")
    pred_path = os.path.join(PRED_DIR, "pred_test.npy")

    np.save(prob_path, prob_all)
    np.save(pred_path, pred_all)

    metrics_csv = os.path.join(OUT_DIR, "metrics.csv")

    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_index", "dice", "meaniou", "hd95", "asd", "pred_voxels", "label_voxels"]
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

        writer.writerow({
            "case_index": "mean",
            "dice": nanmean(dices),
            "meaniou": nanmean(meanious),
            "hd95": nanmean(hd95s),
            "asd": nanmean(asds),
            "pred_voxels": "",
            "label_voxels": "",
        })
    print("=" * 80)
    print("预测评估完成")
    print("mean dice:", format_metric(nanmean(dices)))
    print("mean meaniou:", format_metric(nanmean(meanious)))
    print("mean hd95:", format_metric(nanmean(hd95s)))
    print("mean asd:", format_metric(nanmean(asds)))
    print("prob 保存到:", prob_path)
    print("pred 保存到:", pred_path)
    print("metrics 保存到:", metrics_csv)
    print("可视化保存到:", VIS_DIR)


if __name__ == "__main__":
    main()