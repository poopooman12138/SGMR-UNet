import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


import os
import random
import math
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric

from model_monai import create_model


# =========================================================
# 1. 路径设置
# =========================================================

BASE_DIR = r"C:\Users\ql\PycharmProjects\cervical_PTV"

TRAIN_IMAGE_PATH = os.path.join(BASE_DIR, "npy", "128", "train", "image_train.npy")
TRAIN_LABEL_PATH = os.path.join(BASE_DIR, "npy", "128", "train", "label_train.npy")

TEST_IMAGE_PATH = os.path.join(BASE_DIR, "npy", "128", "test", "image_test.npy")
TEST_LABEL_PATH = os.path.join(BASE_DIR, "npy", "128", "test", "label_test.npy")

SAVE_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(SAVE_DIR, exist_ok=True)


# =========================================================
# 2. 训练参数
# =========================================================

SEED = 42
MODEL_NAME = "oursv3"

# 可选：
# MODEL_NAME = "unet"
# MODEL_NAME = "attunet"
# MODEL_NAME = "unetpp"
# MODEL_NAME = "segresnet"
# MODEL_NAME = "unetr"
# MODEL_NAME = "swinunetr"

# MODEL_NAME = "oursv1"
# MODEL_NAME = "oursv2"
# MODEL_NAME = "oursv3"

IN_CHANNELS = 1
OUT_CHANNELS = 1
IMG_SIZE = (128, 128, 128)
# =========================================================
# 不同模型推荐通道数
# 按原论文 / MONAI 常用配置接近设置
# =========================================================

MODEL_BASE_CHANNELS = {
    "unet": 16,
    "attention_unet": 16,
    "attunet": 16,

    "unetpp": 16,
    "unet++": 16,
    "unetplusplus": 16,

    "segresnet": 16,
    "seg_resnet": 16,

    "unetr": 16,
    "swinunetr": 24,
    "swin_unetr": 24,

    'oursv1': 16,
    'oursv2': 16,
    'oursv3': 16
}

BASE_CHANNELS = MODEL_BASE_CHANNELS[MODEL_NAME.lower()]

EPOCHS = 200
BATCH_SIZE = 1
NUM_WORKERS = 0

LR = 8e-4
WEIGHT_DECAY = 1e-4

THRESHOLD = 0.5
USE_AMP = True

# 边界辅助监督权重(只对 oursv3 这种返回 (seg_logits, edge_logits) 的模型生效)
EDGE_WEIGHT = 0.05

# HD95 / ASD 是否每一轮都算
# 注意：HD95 和 ASD 比 Dice 慢很多
EVAL_SURFACE_METRICS = True


# =========================================================
# 3. 固定随机种子
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# =========================================================
# 4. Dataset
# =========================================================

class CervicalNpyDataset(Dataset):
    def __init__(self, image_path, label_path, training=True):
        """
        image_path: image_train.npy / image_test.npy
        label_path: label_train.npy / label_test.npy

        npy格式:
            image: [N, 1, D, H, W]
            label: [N, 1, D, H, W]
        """
        self.images = np.load(image_path, mmap_mode="r")
        self.labels = np.load(label_path, mmap_mode="r")
        self.training = training

        assert self.images.shape == self.labels.shape, (
            f"image 和 label shape 不一致: {self.images.shape} vs {self.labels.shape}"
        )

        assert len(self.images.shape) == 5, (
            f"数据应该是 [N, C, D, H, W]，但现在是 {self.images.shape}"
        )

        assert self.images.shape[1] == 1, (
            f"通道 C 应该是 1，但现在是 {self.images.shape[1]}"
        )

        print("=" * 80)
        print("加载数据完成")
        print("image path:", image_path)
        print("label path:", label_path)
        print("images shape:", self.images.shape)
        print("labels shape:", self.labels.shape)
        print("images dtype:", self.images.dtype)
        print("labels dtype:", self.labels.dtype)

    def __len__(self):
        return len(self.images)

    def random_flip(self, image, label):
        """
        image: [1, D, H, W]
        label: [1, D, H, W]
        """

        # H方向翻转
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=2)
            label = np.flip(label, axis=2)

        # W方向翻转
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=3)
            label = np.flip(label, axis=3)

        return image, label

    def random_intensity(self, image):
        """
        简单强度增强，只作用于 image。
        image 已经归一化到 [0, 1]。
        """
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.9, 1.1)
            shift = np.random.uniform(-0.05, 0.05)

            image = image * scale + shift
            image = np.clip(image, 0.0, 1.0)

        return image

    def __getitem__(self, index):
        image = self.images[index].astype(np.float32)  # [1, D, H, W]
        label = self.labels[index].astype(np.float32)  # [1, D, H, W]

        label = (label > 0).astype(np.float32)

        if self.training:
            image, label = self.random_flip(image, label)
            image = self.random_intensity(image)

        # np.flip 后可能出现负 stride，转 tensor 前必须 copy
        image = image.copy()
        label = label.copy()

        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).float()

        return {
            "image": image,
            "label": label,
        }


# =========================================================
# 5. 构建 DataLoader
# =========================================================

def build_dataloaders():
    train_dataset = CervicalNpyDataset(
        image_path=TRAIN_IMAGE_PATH,
        label_path=TRAIN_LABEL_PATH,
        training=True
    )

    val_dataset = CervicalNpyDataset(
        image_path=TEST_IMAGE_PATH,
        label_path=TEST_LABEL_PATH,
        training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # 验证建议 batch_size=1，HD95 / ASD 更稳
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    return train_loader, val_loader


# =========================================================
# 6. 构建模型
# =========================================================

def get_logits(model_output):
    """
    统一取主分割输出。

    普通 MONAI 网络:
        output = logits

    UNet++:
        output = list，取最后一个

    oursv3:
        output = (seg_logits, edge_logits)，取 seg_logits
    """
    if isinstance(model_output, list):
        return model_output[-1]

    if isinstance(model_output, tuple):
        return model_output[0]

    return model_output


def mask_to_boundary(mask, kernel_size=3):
    """
    根据真实 mask 生成 3D 边界标签。

    输入:
        mask: [B, 1, D, H, W]

    输出:
        boundary: [B, 1, D, H, W]
    """
    mask = mask.float()
    padding = kernel_size // 2

    # 膨胀
    dilated = F.max_pool3d(
        mask,
        kernel_size=kernel_size,
        stride=1,
        padding=padding
    )

    # 腐蚀
    eroded = 1 - F.max_pool3d(
        1 - mask,
        kernel_size=kernel_size,
        stride=1,
        padding=padding
    )

    boundary = dilated - eroded
    boundary = (boundary > 0).float()

    return boundary


def edge_loss_fn(edge_logits, edge_target, smooth=1e-5):
    """
    边界辅助 loss:
        BCEWithLogitsLoss + DiceLoss

    注意:
        edge_logits 不要提前 sigmoid。
    """
    edge_target = edge_target.float()

    pos = edge_target.sum()
    neg = edge_target.numel() - pos

    pos_weight = neg / (pos + 1e-6)
    pos_weight = torch.clamp(pos_weight, min=1.0, max=20.0)

    bce = F.binary_cross_entropy_with_logits(
        edge_logits,
        edge_target,
        pos_weight=pos_weight
    )

    edge_prob = torch.sigmoid(edge_logits)

    inter = (edge_prob * edge_target).sum()
    dice = (2.0 * inter + smooth) / (
        edge_prob.sum() + edge_target.sum() + smooth
    )

    dice_loss = 1.0 - dice

    return bce + dice_loss


def compute_train_loss(model_output, labels, criterion, edge_weight=0.05):
    """
    兼容普通模型和 oursv3。

    普通模型:
        loss = criterion(logits, labels)

    oursv3:
        loss = seg_loss + edge_weight * edge_loss
    """
    # 普通主分割输出
    logits = get_logits(model_output)
    seg_loss = criterion(logits, labels)

    # 只有 oursv3 这种 tuple 输出才启用边界辅助监督
    if isinstance(model_output, tuple):
        edge_logits = model_output[1]

        edge_target = mask_to_boundary(labels, kernel_size=3)

        # 如果 edge_logits 和 label 尺寸不一致，则自动对齐
        if edge_logits.shape[2:] != edge_target.shape[2:]:
            edge_target = F.interpolate(
                edge_target,
                size=edge_logits.shape[2:],
                mode="nearest"
            )

        edge_loss = edge_loss_fn(edge_logits, edge_target)

        loss = seg_loss + edge_weight * edge_loss

        return loss

    return seg_loss


def build_model(device):
    model = create_model(
        model_name=MODEL_NAME,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        base_channels=BASE_CHANNELS,
        img_size=IMG_SIZE
    )

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 100)
    print("模型构建完成")
    print("模型名称:", MODEL_NAME)
    print("输入尺寸:", IMG_SIZE)
    print("base_channels:", BASE_CHANNELS)
    print(f"总参数量: {total_params / 1e6:.2f} M")
    print(f"可训练参数量: {trainable_params / 1e6:.2f} M")

    return model


# =========================================================
# 7. Loss 和 Metric
# =========================================================

def build_loss():
    """
    MONAI DiceFocalLoss:
    - 输入必须是 logits，不要提前 sigmoid
    - 标签是 [B, 1, D, H, W] 的 0/1 mask
    """

    criterion = DiceFocalLoss(
        include_background=True,
        to_onehot_y=False,
        sigmoid=True,
        softmax=False,
        squared_pred=True,
        reduction="mean",
        gamma=2.0,
        lambda_dice=1.0,
        lambda_focal=1.0
    )

    return criterion


def build_metrics():
    dice_metric = DiceMetric(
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

    return dice_metric, hd95_metric, asd_metric


def tensor_to_float(x):
    """
    把 MONAI metric aggregate 结果安全转成 float。
    遇到 nan / inf 返回 np.nan。
    """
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


@torch.no_grad()
def compute_metrics(logits, labels, dice_metric, hd95_metric, asd_metric):
    """
    logits: [B, 1, D, H, W]
    labels: [B, 1, D, H, W]

    输出:
        dice, hd95, asd
    """

    probs = torch.sigmoid(logits)
    preds = (probs > THRESHOLD).float()
    labels = (labels > 0).float()

    # Dice
    dice_metric.reset()
    dice_metric(y_pred=preds, y=labels)
    dice = tensor_to_float(dice_metric.aggregate())
    dice_metric.reset()

    # HD95 / ASD 需要预测和标签至少都有前景
    # 否则早期训练可能出现 inf / nan
    if not EVAL_SURFACE_METRICS:
        return dice, np.nan, np.nan

    pred_sum = preds.sum().item()
    label_sum = labels.sum().item()

    if pred_sum == 0 or label_sum == 0:
        return dice, np.nan, np.nan

    # HD95
    try:
        hd95_metric.reset()
        hd95_metric(y_pred=preds, y=labels)
        hd95 = tensor_to_float(hd95_metric.aggregate())
        hd95_metric.reset()
    except Exception:
        hd95 = np.nan
        hd95_metric.reset()

    # ASD
    try:
        asd_metric.reset()
        asd_metric(y_pred=preds, y=labels)
        asd = tensor_to_float(asd_metric.aggregate())
        asd_metric.reset()
    except Exception:
        asd = np.nan
        asd_metric.reset()

    return dice, hd95, asd


def nanmean(values):
    values = np.array(values, dtype=np.float32)

    if np.all(np.isnan(values)):
        return np.nan

    return float(np.nanmean(values))


def format_metric(x):
    if x is None:
        return "nan"

    try:
        if math.isnan(float(x)):
            return "nan"
    except Exception:
        return "nan"

    return f"{float(x):.4f}"


# =========================================================
# 8. 训练一个 epoch
# =========================================================

def train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    dice_metric,
    hd95_metric,
    asd_metric,
    device,
    scaler=None
):
    model.train()

    losses = []
    dices = []

    pbar = tqdm(train_loader, desc="Train", leave=False)

    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                logits = get_logits(outputs)

                loss = compute_train_loss(
                    model_output=outputs,
                    labels=labels,
                    criterion=criterion,
                    edge_weight=EDGE_WEIGHT
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        else:
            outputs = model(images)
            logits = get_logits(outputs)

            loss = compute_train_loss(
                model_output=outputs,
                labels=labels,
                criterion=criterion,
                edge_weight=EDGE_WEIGHT
            )

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            dice, _, _ = compute_metrics(
                logits=logits,
                labels=labels,
                dice_metric=dice_metric,
                hd95_metric=hd95_metric,
                asd_metric=asd_metric
            )

        losses.append(loss.item())
        dices.append(dice)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "dice": format_metric(dice),
        })

    train_loss = float(np.mean(losses))
    train_dice = nanmean(dices)

    return train_loss, train_dice


# =========================================================
# 9. 验证一个 epoch
# =========================================================

@torch.no_grad()
def validate_one_epoch(
    model,
    val_loader,
    criterion,
    dice_metric,
    hd95_metric,
    asd_metric,
    device
):
    model.eval()

    losses = []
    dices = []
    hd95s = []
    asds = []

    pbar = tqdm(val_loader, desc="Val", leave=False)

    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        outputs = model(images)
        logits = get_logits(outputs)

        loss = criterion(logits, labels)

        dice, hd95, asd = compute_metrics(
            logits=logits,
            labels=labels,
            dice_metric=dice_metric,
            hd95_metric=hd95_metric,
            asd_metric=asd_metric
        )

        losses.append(loss.item())
        dices.append(dice)
        hd95s.append(hd95)
        asds.append(asd)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "dice": format_metric(dice),
            "hd95": format_metric(hd95),
            "asd": format_metric(asd),
        })

    val_loss = float(np.mean(losses))
    val_dice = nanmean(dices)
    val_hd95 = nanmean(hd95s)
    val_asd = nanmean(asds)

    return val_loss, val_dice, val_hd95, val_asd


# =========================================================
# 10. 保存模型
# =========================================================

def save_checkpoint(
    save_path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_dice
):
    checkpoint = {
        "epoch": epoch,
        "best_dice": best_dice,
        "model_name": MODEL_NAME,
        "base_channels": BASE_CHANNELS,
        "img_size": IMG_SIZE,
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
    }

    torch.save(checkpoint, save_path)


# =========================================================
# 11. 主函数
# =========================================================

def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("当前设备:", device)
    print("模型名称:", MODEL_NAME)
    print("保存目录:", SAVE_DIR)

    train_loader, val_loader = build_dataloaders()

    model = build_model(device)

    criterion = build_loss()

    dice_metric, hd95_metric, asd_metric = build_metrics()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.1,
        patience=5
    )

    scaler = None
    if device.type == "cuda" and USE_AMP:
        scaler = torch.amp.GradScaler('cuda')
        print("使用 AMP 混合精度训练")
    else:
        print("不使用 AMP")

    best_dice = -1.0

    best_model_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}_best_model.pth")
    last_model_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}_last_model.pth")
    log_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}_train_log.txt")

    for epoch in range(1, EPOCHS + 1):
        print("=" * 80)
        print(f"Epoch [{epoch}/{EPOCHS}]")

        train_loss, train_dice = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            dice_metric=dice_metric,
            hd95_metric=hd95_metric,
            asd_metric=asd_metric,
            device=device,
            scaler=scaler
        )

        val_loss, val_dice, val_hd95, val_asd = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            dice_metric=dice_metric,
            hd95_metric=hd95_metric,
            asd_metric=asd_metric,
            device=device
        )

        scheduler.step(val_dice)

        current_lr = optimizer.param_groups[0]["lr"]

        log_text = (
            f"Epoch {epoch:03d} | "
            f"lr={current_lr:.6f} | "
            f"train_loss={train_loss:.4f} | "
            f"train_dice={format_metric(train_dice)} | "
            f"val_loss={val_loss:.4f} | "
            f"val_dice={format_metric(val_dice)} | "
            f"val_hd95={format_metric(val_hd95)} | "
            f"val_asd={format_metric(val_asd)}"
        )

        print(log_text)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(log_text + "\n")

        save_checkpoint(
            save_path=last_model_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_dice=best_dice
        )

        if not math.isnan(val_dice) and val_dice > best_dice:
            best_dice = val_dice

            save_checkpoint(
                save_path=best_model_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_dice=best_dice
            )

            print(f"保存最佳模型: {best_model_path}")
            print(f"当前最佳 val_dice: {best_dice:.4f}")

    print("=" * 80)
    print("训练完成")
    print(f"最佳 val_dice: {format_metric(best_dice)}")
    print(f"最佳模型路径: {best_model_path}")
    print(f"最后模型路径: {last_model_path}")
    print(f"训练日志路径: {log_path}")


if __name__ == "__main__":
    main()