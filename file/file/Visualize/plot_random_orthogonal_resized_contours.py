from pathlib import Path
import csv

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]

IMAGE_PATH_CANDIDATES = [
    ROOT_DIR / "test" / "image_test.npy",
    ROOT_DIR / "npy" / "128" / "test" / "image_test.npy",
]
LABEL_PATH_CANDIDATES = [
    ROOT_DIR / "test" / "label_test.npy",
    ROOT_DIR / "npy" / "128" / "test" / "label_test.npy",
]

SAVE_DIR = ROOT_DIR / "visualization_results"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = SAVE_DIR / "random_cases_320_orthogonal_contours.png"
OUT_PDF = SAVE_DIR / "random_cases_320_orthogonal_contours.pdf"
OUT_CSV = SAVE_DIR / "random_cases_320_orthogonal_contours.csv"

TARGET_SHAPE = (384, 384, 384)
NUM_RANDOM_CASES = 3
RANDOM_SEED = 42
ROTATE_K = 0

GT_COLOR = "#ff1f1f"
MODEL_CONFIGS = [
    {
        "name": "Attention U-Net",
        "pred_path": ROOT_DIR / "results" / "attunet" / "pred_npy" / "pred_test.npy",
        "metrics_path": ROOT_DIR / "results" / "attunet" / "metrics.csv",
        "color": "#0066ff",
    },
    {
        "name": "SegResNet",
        "pred_path": ROOT_DIR / "results" / "segresnet" / "pred_npy" / "pred_test.npy",
        "metrics_path": ROOT_DIR / "results" / "segresnet" / "metrics.csv",
        "color": "#ffd400",
    },
    {
        "name": "Ours",
        "pred_path": ROOT_DIR / "results" / "oursv2" / "pred_npy" / "pred_test.npy",
        "metrics_path": ROOT_DIR / "results" / "oursv2" / "metrics.csv",
        "color": "#00cc44",
    },
]


def first_existing_path(paths):
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of these files exists: " + ", ".join(str(p) for p in paths))


def ensure_3d(volume):
    if volume.ndim == 4:
        return volume[0]
    if volume.ndim == 3:
        return volume
    raise ValueError(f"Expected [1,D,H,W] or [D,H,W], got {volume.shape}")


def read_metrics(metrics_path):
    rows = {}
    with open(metrics_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_index = row.get("case_index", "")
            if case_index == "" or case_index == "mean":
                continue
            parsed = {"case_index": int(case_index)}
            for key in ("dice", "hd95", "asd", "pred_voxels", "label_voxels"):
                value = row.get(key, "")
                parsed[key] = float(value) if value != "" else np.nan
            rows[parsed["case_index"]] = parsed
    return rows


def build_prediction_index_map(preds, labels, metrics_path):
    if len(preds) == len(labels):
        return {i: i for i in range(len(labels))}

    metrics = read_metrics(metrics_path)
    source_by_label_voxels = {}
    for source_index, row in metrics.items():
        label_voxels = row.get("label_voxels", np.nan)
        if np.isfinite(label_voxels):
            source_by_label_voxels[int(round(label_voxels))] = source_index

    mapping = {}
    for case_index in range(len(labels)):
        label_voxels = int(np.sum(labels[case_index] > 0))
        if label_voxels not in source_by_label_voxels:
            raise RuntimeError(
                f"Cannot align {metrics_path} for current case {case_index}: "
                f"label_voxels={label_voxels}"
            )
        mapping[case_index] = source_by_label_voxels[label_voxels]

    return mapping


def load_predictions(labels):
    predictions = {}
    index_maps = {}

    for config in MODEL_CONFIGS:
        preds = np.load(config["pred_path"], mmap_mode="r")
        index_map = build_prediction_index_map(preds, labels, config["metrics_path"])
        predictions[config["name"]] = preds
        index_maps[config["name"]] = index_map

        mapped = [index_map[i] for i in range(len(labels))]
        print(
            f"{config['name']}: pred_shape={preds.shape}, "
            f"source_range={min(mapped)}-{max(mapped)}"
        )

    return predictions, index_maps


def select_random_cases(labels):
    valid_indices = [
        case_index
        for case_index in range(len(labels))
        if np.sum(labels[case_index] > 0) > 0
    ]
    if len(valid_indices) < NUM_RANDOM_CASES:
        raise RuntimeError(f"Need {NUM_RANDOM_CASES} valid cases, found {len(valid_indices)}")

    rng = np.random.default_rng(RANDOM_SEED)
    selected = rng.choice(valid_indices, size=NUM_RANDOM_CASES, replace=False)
    return [int(x) for x in selected]


def nearest_indices(source_size, target_size):
    source_positions = (np.arange(target_size) + 0.5) * source_size / target_size - 0.5
    indices = np.rint(source_positions).astype(np.intp)
    return np.clip(indices, 0, source_size - 1)


def resize_volume(volume, target_shape):
    z_idx = nearest_indices(volume.shape[0], target_shape[0])
    y_idx = nearest_indices(volume.shape[1], target_shape[1])
    x_idx = nearest_indices(volume.shape[2], target_shape[2])
    return volume[np.ix_(z_idx, y_idx, x_idx)]


def resize_image(volume):
    return resize_volume(volume.astype(np.float32), TARGET_SHAPE).astype(np.float32)


def resize_mask(volume):
    resized = resize_volume((volume > 0).astype(np.uint8), TARGET_SHAPE)
    return (resized > 0).astype(np.uint8)


def normalize_ct_slice(image2d):
    image2d = image2d.astype(np.float32)
    p1, p99 = np.percentile(image2d, (1, 99))
    if p99 - p1 < 1e-6:
        return np.zeros_like(image2d, dtype=np.float32)
    image2d = np.clip(image2d, p1, p99)
    return (image2d - p1) / (p99 - p1)


def rotate_for_display(image2d):
    if ROTATE_K == 0:
        return image2d
    return np.rot90(image2d, k=ROTATE_K)


def best_orthogonal_indices(label_3d):
    if np.sum(label_3d > 0) == 0:
        return {
            "coronal": label_3d.shape[1] // 2,
            "sagittal": label_3d.shape[2] // 2,
            "transverse": label_3d.shape[0] // 2,
        }

    coronal_area = label_3d.sum(axis=(0, 2))
    sagittal_area = label_3d.sum(axis=(0, 1))
    transverse_area = label_3d.sum(axis=(1, 2))

    return {
        "coronal": int(np.argmax(coronal_area)),
        "sagittal": int(np.argmax(sagittal_area)),
        "transverse": int(np.argmax(transverse_area)),
    }


def extract_plane(volume, plane_name, plane_index):
    if plane_name == "coronal":
        return volume[:, plane_index, :]
    if plane_name == "sagittal":
        return volume[:, :, plane_index]
    if plane_name == "transverse":
        return volume[plane_index, :, :]
    raise ValueError(f"Unsupported plane: {plane_name}")


def draw_panel(ax, image2d, gt2d, pred_dict, title, index_text):
    image2d = rotate_for_display(normalize_ct_slice(image2d))
    gt2d = rotate_for_display(gt2d)

    ax.imshow(image2d, cmap="gray")

    if np.max(gt2d) > 0:
        ax.contour(gt2d, levels=[0.5], colors=GT_COLOR, linewidths=1.4)

    for config in MODEL_CONFIGS:
        pred2d = rotate_for_display(pred_dict[config["name"]])
        if np.max(pred2d) > 0:
            ax.contour(
                pred2d,
                levels=[0.5],
                colors=config["color"],
                linewidths=1.15,
            )

    ax.set_title(title, fontsize=11, pad=5)
    ax.text(
        0.03,
        0.04,
        index_text,
        transform=ax.transAxes,
        fontsize=8,
        color="white",
        bbox={
            "facecolor": "black",
            "alpha": 0.55,
            "edgecolor": "none",
            "pad": 1.5,
        },
    )
    ax.axis("off")


def make_figure(images, labels, predictions, index_maps, selected_cases):
    plane_specs = [
        ("coronal", "Coronal", "y"),
        ("sagittal", "Sagittal", "x"),
        ("transverse", "Transverse", "z"),
    ]

    fig, axes = plt.subplots(
        len(selected_cases),
        len(plane_specs),
        figsize=(12, 11),
        dpi=300,
    )
    if len(selected_cases) == 1:
        axes = axes[None, :]

    csv_rows = []

    for row_index, case_index in enumerate(selected_cases):
        print(f"Processing case {case_index} -> resize {TARGET_SHAPE}")
        image_3d = resize_image(ensure_3d(images[case_index]))
        label_3d = resize_mask(ensure_3d(labels[case_index]))

        resized_preds = {}
        source_indices = {}
        for config in MODEL_CONFIGS:
            name = config["name"]
            source_index = index_maps[name][case_index]
            source_indices[name] = source_index
            resized_preds[name] = resize_mask(ensure_3d(predictions[name][source_index]))

        plane_indices = best_orthogonal_indices(label_3d)

        csv_row = {
            "case_index": case_index,
            "target_shape": "320x320x320",
            "coronal_y": plane_indices["coronal"],
            "sagittal_x": plane_indices["sagittal"],
            "transverse_z": plane_indices["transverse"],
            "attention_unet_source_index": source_indices["Attention U-Net"],
            "segresnet_source_index": source_indices["SegResNet"],
            "oursv2_source_index": source_indices["Ours"],
        }
        csv_rows.append(csv_row)

        for col_index, (plane_name, plane_title, axis_name) in enumerate(plane_specs):
            plane_index = plane_indices[plane_name]
            pred_dict = {
                config["name"]: extract_plane(resized_preds[config["name"]], plane_name, plane_index)
                for config in MODEL_CONFIGS
            }
            title = plane_title if row_index == 0 else ""
            draw_panel(
                axes[row_index, col_index],
                extract_plane(image_3d, plane_name, plane_index),
                extract_plane(label_3d, plane_name, plane_index),
                pred_dict,
                title=title,
                index_text=f"{axis_name}={plane_index}",
            )

            if col_index == 0:
                axes[row_index, col_index].text(
                    -0.12,
                    0.5,
                    f"Case {case_index:03d}",
                    transform=axes[row_index, col_index].transAxes,
                    fontsize=11,
                    va="center",
                    ha="right",
                    rotation=90,
                    fontweight="bold",
                )

    legend_lines = [
        mlines.Line2D([], [], color=GT_COLOR, linewidth=2.0, label="GT"),
    ]
    for config in MODEL_CONFIGS:
        legend_lines.append(
            mlines.Line2D(
                [],
                [],
                color=config["color"],
                linewidth=2.0,
                label=config["name"],
            )
        )

    fig.legend(
        handles=legend_lines,
        loc="lower center",
        ncol=4,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_CSV}")


def main():
    image_path = first_existing_path(IMAGE_PATH_CANDIDATES)
    label_path = first_existing_path(LABEL_PATH_CANDIDATES)

    images = np.load(image_path, mmap_mode="r")
    labels = np.load(label_path, mmap_mode="r")

    if len(images) != len(labels):
        raise ValueError(f"Image/label count mismatch: {len(images)} vs {len(labels)}")

    print(f"image_path: {image_path}")
    print(f"label_path: {label_path}")
    print(f"images: {images.shape}, labels: {labels.shape}")
    print(f"random_seed: {RANDOM_SEED}")

    selected_cases = select_random_cases(labels)
    print(f"Selected random cases: {selected_cases}")

    predictions, index_maps = load_predictions(labels)
    make_figure(images, labels, predictions, index_maps, selected_cases)


if __name__ == "__main__":
    main()
