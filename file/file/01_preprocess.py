import os
import SimpleITK as sitk
import numpy as np
from scipy.ndimage import zoom
import matplotlib.pyplot as plt


# =========================
# 工具函数
# =========================

def visualize_slice(image, label, case_name="case", save_dir=None, show=True, slice_index=None):
    """
    在 image 图上显示 label 的红色轮廓

    image: [C, D, H, W]
    label: [C, D, H, W]
    """
    assert image.shape == label.shape, f"image和label形状不一致: {image.shape}, {label.shape}"

    C, D, H, W = image.shape

    img_3d = image[0]   # [D, H, W]
    lbl_3d = label[0]   # [D, H, W]

    # 默认找 label 面积最大的切片
    if slice_index is None:
        label_area = lbl_3d.sum(axis=(1, 2))
        if label_area.max() > 0:
            slice_index = int(label_area.argmax())
        else:
            slice_index = D // 2

    img_slice = img_3d[slice_index]
    lbl_slice = lbl_3d[slice_index]

    plt.figure(figsize=(6, 6))
    plt.imshow(img_slice, cmap="gray")

    # 只画红色轮廓
    if np.any(lbl_slice > 0):
        plt.contour(lbl_slice, levels=[0.5], colors='r', linewidths=1.5)

    plt.title(f"{case_name} z={slice_index}")
    plt.axis("off")
    plt.tight_layout()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{case_name}_z{slice_index}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"可视化已保存：{save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def load_nii_image(file_path):
    """
    读取nii图像。
    SimpleITK转numpy后shape是 [D, H, W]，也就是 [z, y, x]
    """
    image = sitk.ReadImage(file_path)
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    spacing = image.GetSpacing()[::-1]  # 转成 [z, y, x]
    return array, spacing


def load_nii_label(file_path):
    """
    读取nii标签。
    """
    image = sitk.ReadImage(file_path)
    array = sitk.GetArrayFromImage(image).astype(np.uint8)
    spacing = image.GetSpacing()[::-1]
    array = (array > 0).astype(np.uint8)
    return array, spacing


def find_body_mask(patient_dir):
    """
    兼容 mask_Body.nii.gz / mask_BODY.nii.gz
    """
    candidates = [
        "mask_Body.nii.gz",
        "mask_BODY.nii.gz",
        "mask_body.nii.gz",
    ]

    for name in candidates:
        path = os.path.join(patient_dir, name)
        if os.path.exists(path):
            return path

    return None


def find_target_mask(patient_dir, roi_name="mask_PTV.nii.gz"):
    """
    优先找 mask_PTV.nii.gz。
    如果没有，则找 mask_PCTV.nii.gz。
    两个都没有就返回 None。
    """
    ptv_path = os.path.join(patient_dir, roi_name)
    pctv_path = os.path.join(patient_dir, "mask_PCTV.nii.gz")

    if os.path.exists(ptv_path):
        return ptv_path

    if os.path.exists(pctv_path):
        return pctv_path

    return None


def get_bbox_from_mask(mask, margin=2):
    """
    根据 mask_Body 计算 bounding box。
    mask shape: [D, H, W]
    """
    coords = np.argwhere(mask > 0)

    if coords.size == 0:
        raise ValueError("mask_Body 中没有非零区域！")

    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)

    zmin = max(zmin - margin, 0)
    ymin = max(ymin - margin, 0)
    xmin = max(xmin - margin, 0)

    zmax = min(zmax + margin + 1, mask.shape[0])
    ymax = min(ymax + margin + 1, mask.shape[1])
    xmax = min(xmax + margin + 1, mask.shape[2])

    return zmin, zmax, ymin, ymax, xmin, xmax


def crop_by_bbox(image, bbox):
    """
    根据 bbox 裁剪 3D 图像。
    image shape: [D, H, W]
    """
    zmin, zmax, ymin, ymax, xmin, xmax = bbox
    return image[zmin:zmax, ymin:ymax, xmin:xmax]


def apply_resample_image(image, old_spacing, new_spacing, order=3):
    """
    重采样医学图像。
    """
    resize_factor = np.array(old_spacing) / np.array(new_spacing)
    resampled = zoom(image, resize_factor, order=order, mode="nearest")
    return resampled


def apply_resample_label(label, old_spacing, new_spacing, order=0):
    """
    重采样标签。
    标签必须用最近邻插值。
    """
    resize_factor = np.array(old_spacing) / np.array(new_spacing)
    resampled = zoom(label, resize_factor, order=order, mode="nearest")
    resampled = (resampled > 0).astype(np.uint8)
    return resampled


def apply_resize_image(image, new_shape, order=3):
    """
    resize 图像到目标形状。
    """
    factors = [t / s for t, s in zip(new_shape, image.shape)]
    resized = zoom(image, factors, order=order, mode="nearest")
    return resized.astype(np.float32)


def apply_resize_label(label, new_shape, order=0):
    """
    resize 标签到目标形状。
    标签必须用最近邻插值。
    """
    factors = [t / s for t, s in zip(new_shape, label.shape)]
    resized = zoom(label, factors, order=order, mode="nearest")
    resized = (resized > 0).astype(np.uint8)
    return resized


def apply_windowing(image, center, width):
    """
    应用窗位窗宽。
    """
    low = center - width / 2
    high = center + width / 2
    windowed = np.clip(image, low, high)
    return windowed


def apply_normalize(image_array):
    """
    归一化到 [0, 1]。
    """
    min_val = np.min(image_array)
    max_val = np.max(image_array)

    if max_val > min_val:
        normalized = (image_array - min_val) / (max_val - min_val)
    else:
        normalized = np.zeros_like(image_array)

    return normalized.astype(np.float32)


# =========================
# 单个病例处理
# =========================

def process_singlecase(image_path, label_path):
    """
    预处理单个病人的图像和标签。

    输出：
        image: shape [1, D, H, W]
        label: shape [1, D, H, W]
    """
    patient_dir = os.path.dirname(image_path)

    bodymask_path = find_body_mask(patient_dir)

    if bodymask_path is None:
        raise FileNotFoundError(f"找不到 mask_Body.nii.gz：{patient_dir}")

    image_raw, spacing_image = load_nii_image(image_path)
    label_raw, spacing_label = load_nii_label(label_path)
    body_mask, _ = load_nii_label(bodymask_path)

    bbox = get_bbox_from_mask(body_mask, margin=2)

    image_crop = crop_by_bbox(image_raw, bbox)
    label_crop = crop_by_bbox(label_raw, bbox)

    image_resampled = apply_resample_image(
        image_crop,
        spacing_image,
        target_spacing,
        order=3
    )

    label_resampled = apply_resample_label(
        label_crop,
        spacing_label,
        target_spacing,
        order=0
    )

    print(f"image_resampled shape: {image_resampled.shape}")
    print(f"label_resampled shape: {label_resampled.shape}")

    image_resized = apply_resize_image(
        image_resampled,
        target_shape,
        order=3
    )

    label_resized = apply_resize_label(
        label_resampled,
        target_shape,
        order=0
    )

    image_windowed = apply_windowing(
        image_resized,
        window_center,
        window_width
    )

    image_normalized = apply_normalize(image_windowed)

    # label 不要做 min-max normalize，直接二值化
    label_binary = (label_resized > 0).astype(np.uint8)

    # =========================
    # 关键修改在这里
    # =========================
    # 原来是 TensorFlow 格式：
    # [D,H,W] -> [H,W,D,1]
    #
    # 现在改成 PyTorch 格式：
    # [D,H,W] -> [C,D,H,W]
    image = image_normalized[np.newaxis, :, :, :].astype(np.float32)
    label = label_binary[np.newaxis, :, :, :].astype(np.uint8)

    # visualize_slice(image, label)     #可视化

    return image, label


# =========================
# 批量处理
# =========================

def process_batchcase(root_dir, roi_name, save_image_path, save_label_path, skip_cases=None):
    """
    批量处理病例，并保存为 PyTorch 格式：

    image.npy: [N, 1, D, H, W]
    label.npy: [N, 1, D, H, W]
    """
    if skip_cases is None:
        skip_cases = []

    patient_dirs = []

    for fname in os.listdir(root_dir):
        if fname in skip_cases:
            continue

        patient_path = os.path.join(root_dir, fname)

        if os.path.isdir(patient_path):
            patient_dirs.append(patient_path)

    patient_dirs = sorted(
        patient_dirs,
        key=lambda x: int(os.path.basename(x)) if os.path.basename(x).isdigit() else os.path.basename(x)
    )

    x = []
    y = []
    saved_names = []

    for patient_dir in patient_dirs:
        case_name = os.path.basename(patient_dir)

        image_path = os.path.join(patient_dir, "image.nii.gz")
        label_path = find_target_mask(patient_dir, roi_name=roi_name)

        if not os.path.exists(image_path):
            print(f"跳过 {case_name}，找不到 image.nii.gz")
            continue

        if label_path is None:
            print(f"跳过 {case_name}，找不到 mask_PTV.nii.gz 或 mask_PCTV.nii.gz")
            continue

        body_path = find_body_mask(patient_dir)

        if body_path is None:
            print(f"跳过 {case_name}，找不到 mask_Body.nii.gz")
            continue

        try:
            image, label = process_singlecase(image_path, label_path)
        except Exception as e:
            print(f"跳过 {case_name}，处理失败：{e}")
            continue

        print(f"{case_name} done, image shape={image.shape}, label shape={label.shape}")

        x.append(image)
        y.append(label)
        saved_names.append(case_name)

    if len(x) == 0:
        raise RuntimeError(f"{root_dir} 没有成功处理任何病例！")

    # 关键：不要直接 np.save(list)
    # 应该 stack 成真正的 5D 数组
    x = np.stack(x, axis=0).astype(np.float32)  # [N,1,D,H,W]
    y = np.stack(y, axis=0).astype(np.uint8)    # [N,1,D,H,W]

    print("最终 image shape:", x.shape)
    print("最终 label shape:", y.shape)
    print("image dtype:", x.dtype)
    print("label dtype:", y.dtype)

    os.makedirs(os.path.dirname(save_image_path), exist_ok=True)
    os.makedirs(os.path.dirname(save_label_path), exist_ok=True)

    np.save(save_image_path, x)
    np.save(save_label_path, y)

    case_name_path = os.path.join(os.path.dirname(save_image_path), "case_names.npy")
    np.save(case_name_path, np.array(saved_names))

    print(f"image 保存到：{save_image_path}")
    print(f"label 保存到：{save_label_path}")
    print(f"case_names 保存到：{case_name_path}")


# =========================
# 主程序
# =========================

if __name__ == "__main__":
    # ========== 参数配置 ==========
    target_spacing = (1.2, 1.2, 1.2)
    target_shape = (128, 128, 128)

    window_center = 60
    window_width = 600

    train_dir = r"nii/train"
    test_dir = r"nii/test"

    roi_name_ = "mask_PTV.nii.gz"

    train_image_save_path = r"npy/128/train/image_train.npy"
    train_label_save_path = r"npy/128/train/label_train.npy"

    test_image_save_path = r"npy/128/test/image_test.npy"
    test_label_save_path = r"npy/128/test/label_test.npy"

    train_skip_cases = ["12", "141", "20", "33"]
    test_skip_cases = ["10", "3", "4"]

    process_batchcase(
        root_dir=train_dir,
        roi_name=roi_name_,
        save_image_path=train_image_save_path,
        save_label_path=train_label_save_path,
        skip_cases=train_skip_cases
    )

    process_batchcase(
        root_dir=test_dir,
        roi_name=roi_name_,
        save_image_path=test_image_save_path,
        save_label_path=test_label_save_path,
        skip_cases=test_skip_cases
    )

    print("process done")